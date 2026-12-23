"""Run a short LoRA VQA pilot and rank tiles for natural-language queries."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from spatial_vqa.model import SatelliteVLM, cached_features


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("data/model"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--out", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(29)
    rng = random.Random(29)
    records = [json.loads(line) for line in (args.prepared / "questions.jsonl").read_text().splitlines()]
    family = defaultdict(list)
    for row in records:
        family[row["split"], row["family"]].append(row)
    names = ("presence", "comparison", "count", "scene")
    train = [row for name in names for row in rng.sample(family["train",name],6)]
    holdout = [row for name in names for row in rng.sample(family["test",name],6)]
    pool = defaultdict(dict)
    for row in records:
        if row["split"] == "test" and row["answer"] in {"yes","no"}:
            pool[row["question"]][row["image_id"]] = row
    queries = sorted((name,rows) for name,rows in pool.items()
                     if len(rows)>=3 and len({r["answer"] for r in rows.values()})==2)
    queries = sorted(queries, key=lambda item:(-len(item[1]),item[0]))[:3]
    retrieval = [(name,list(rows.values())) for name,rows in queries]
    scene_rows = [
        {**r, "answer": "yes" if r["answer"] == "urban" else "no"}
        for r in family["test", "scene"]
    ]
    retrieval.append(("Does the image show an urban area?", scene_rows))
    assert retrieval, "No relevant and irrelevant images for the same test query"
    image_ids = {r["image_id"] for r in train + holdout + [r for _,rows in retrieval for r in rows]}
    engine = SatelliteVLM(args.model, threads=2)
    paths = {key: args.prepared / "images" / f"{key}.png" for key in image_ids}
    lookup, features = cached_features(engine,paths,args.out.parent/"feature-cache")

    def scores(rows, image_ids=None):
        images = image_ids if image_ids is not None else [r["image_id"] for r in rows]
        tokens = [engine.encode(r["question"],r["options"]) for r in rows]
        return engine.logits(tokens,[len(r["options"]) for r in rows],features[[lookup[i] for i in images]])

    @torch.no_grad()
    def evaluate(rows, images=None):
        result=[]
        for offset in range(0,len(rows),8):
            batch=rows[offset:offset+8]
            keys=None if images is None else images[offset:offset+8]
            result.extend(r["options"][i] for r,i in zip(batch,scores(batch,keys).argmax(1).tolist(),strict=True))
        return result

    @torch.no_grad()
    def rank():
        results=[]
        for question, rows in retrieval:
            ranked=[]
            for offset in range(0,len(rows),8):
                batch = [{**row, "question": question, "options": ("yes", "no")}
                         for row in rows[offset:offset+8]]
                prob = scores(batch).softmax(1)
                for row,row_prob in zip(batch,prob,strict=True):
                    ranked.append({"image_id":row["image_id"],"yes_score":float(row_prob[0]),
                                   "relevant":row["answer"]=="yes"})
            ranked.sort(key=lambda r:(-r["yes_score"],r["image_id"]))
            n=sum(r["relevant"] for r in ranked)
            hit=sum(r["relevant"] for r in ranked[:5])
            dcg=sum(r["relevant"]/math.log2(i+2) for i,r in enumerate(ranked[:5]))
            ideal=sum(1/math.log2(i+2) for i in range(min(5,n)))
            results.append({"question":question,"gallery_size":len(ranked),"positives":n,
                            "hit_at_1":ranked[0]["relevant"],"recall_at_5":hit/n,"ndcg_at_5":dcg/ideal,"ranking":ranked})
        return results

    before=evaluate(holdout)
    save(args.out/"retrieval.json",{"queries":rank(),"method":"Frozen VLM relevance reranking of labeled held-out tiles"})
    engine.apply_lora(rank=4,last_layers=4)
    optimizer=torch.optim.AdamW([p for p in engine.model.parameters() if p.requires_grad],lr=0.001)
    rng.shuffle(train)
    losses=[]
    for start in range(0,len(train),6):
        batch=train[start:start+6]
        optimizer.zero_grad()
        labels=torch.tensor([r["options"].index(r["answer"]) for r in batch])
        loss=F.cross_entropy(scores(batch),labels)
        loss.backward()
        optimizer.step()
        losses.append(round(loss.item(),5))
        print(f"LoRA step {len(losses)}/4",flush=True)
    engine.save_adapter(args.out/"pilot-adapter.safetensors",4,4)
    after=evaluate(holdout)
    test_keys=sorted({r["image_id"] for r in holdout})
    shuffle=dict(zip(test_keys,test_keys[1:]+test_keys[:1],strict=True))
    control=evaluate(holdout,[shuffle[r["image_id"]] for r in holdout])
    def correct(predictions):
        return sum(a==r["answer"] for r,a in zip(holdout,predictions,strict=True))
    evidence={"test_questions":len(holdout),"test_images":len(test_keys),"train_questions":len(train),
              "steps":len(losses),"losses":losses,
              "base_correct":correct(before),"tuned_correct":correct(after),
              "tuned_shuffled_correct":correct(control),
              "results":[{**r,"base":b,"tuned":a,"shuffled":c}
                         for r,b,a,c in zip(holdout,before,after,control,strict=True)]}
    save(args.out/"vqa.json",evidence)
    print({k:v for k,v in evidence.items() if k!="results"},flush=True)


if __name__=="__main__":
    main()
