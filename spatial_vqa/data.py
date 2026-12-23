"""Prepare image-disjoint closed-choice questions from the RSVQA-LR pilot."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import re
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

CHOICES = {
    "presence": ("yes", "no"),
    "comparison": ("yes", "no"),
    "scene": ("rural", "urban"),
    "count": ("0", "1 to 10", "11 to 100", "101 to 1000", "more than 1000"),
}
SEED = 29
MIRROR = "https://huggingface.co/datasets/isp-uv-es/rsvqa-lr-taco/tree/66e203bd9ba1cb113f0cef51211cc8ffcc669efb"


def question_family(question, answer):
    value = answer.strip().lower()
    if value.isdecimal():
        count = int(value)
        bound = next(i for i, ceiling in enumerate((0, 10, 100, 1000, float("inf"))) if count <= ceiling)
        return "count", CHOICES["count"][bound]
    if value in CHOICES["scene"]:
        return "scene", value
    if value in CHOICES["presence"]:
        phrase = re.sub(r"\s+", " ", question.lower())
        comparison = re.search(r"\bthan\b|\bequal\b|\bas (?:many|much)\b", phrase)
        return ("comparison" if comparison else "presence"), value
    raise ValueError(f"Unrecognized RSVQA answer value {answer!r}")


def choices_for(family, example_id):
    options = list(CHOICES[family])
    random.Random(f"{SEED}:{example_id}").shuffle(options)
    return options


def image_split(image_ids):
    unique = set(image_ids)
    if len(unique) != len(image_ids) or len(unique) != 100:
        raise ValueError("Expected 100 distinct image hashes in the published mirror")
    ids = sorted(unique, key=lambda v: hashlib.sha256(f"{SEED}:{v}".encode()).hexdigest())
    return {key: "train" if i < 60 else "validation" if i < 76 else "test"
            for i, key in enumerate(ids)}


def prepare(archive_path, folder):
    folder.mkdir(parents=True, exist_ok=True)
    images = folder / "images"
    images.mkdir(exist_ok=True)
    rows = []
    raw_answers = Counter()
    with ZipFile(archive_path) as archive:
        catalogue = [name for name in archive.namelist() if name.endswith("sample.parquet")]
        if len(catalogue) != 1:
            raise ValueError("Expected a single image catalogue")
        table = pq.read_table(pa.BufferReader(archive.read(catalogue[0]))).to_pylist()
        split = image_split([row["ml:image_id"] for row in table])
        for row in table:
            key = row["ml:image_id"]
            tile = PurePosixPath(row["internal:relative_path"])
            if len(tile.parts) != 1 or not str(tile).isdecimal() or not re.fullmatch("[a-f0-9]{40}", key):
                raise ValueError("Unexpected mirror image path or hash")
            content = archive.read(f"DATA/{tile}/image.png")
            if hashlib.sha1(content).hexdigest() != key:
                raise ValueError(f"Image checksum mismatch for tile {tile}")
            target = images / f"{key}.png"
            if not target.exists():
                temporary = target.with_suffix(".png.part")
                temporary.write_bytes(content)
                temporary.replace(target)
            elif target.read_bytes() != content:
                raise ValueError(f"Conflicting image bytes for {key}")
            questions = row["ml:qa_question"]
            answers = row["ml:qa_answer"]
            if len(questions) != row["ml:n_questions"] or row["ml:split_original"] != "validation":
                raise ValueError("Unexpected question count or source split")
            for i, (question, answer) in enumerate(zip(questions, answers, strict=True)):
                question = " ".join(question.split())
                family, label = question_family(question, answer)
                raw_answers[family] += 1
                example = f"{key}:{i}"
                rows.append({
                    "id": example, "image_id": key, "split": split[key],
                    "question": question, "raw_answer": answer, "family": family,
                    "answer": label, "options": choices_for(family, example),
                })
    if len(rows) != 2000:
        raise ValueError(f"Expected 2,000 question records, read {len(rows)}")
    output = folder / "questions.jsonl"
    temporary = output.with_suffix(".jsonl.part")
    temporary.write_text("".join(json.dumps(item) + "\n" for item in rows))
    temporary.replace(output)
    with Path(archive_path).open("rb") as handle:
        archive_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    stats = {"source": MIRROR, "archive_sha256": archive_sha,
             "split_method": "SHA-256 sort of image identifiers with seed 29",
             "splits": {name: {
                 "images": sum(s == name for s in split.values()),
                 "questions": sum(r["split"] == name for r in rows),
                 "families": dict(Counter(r["family"] for r in rows if r["split"] == name)),
             } for name in ("train", "validation", "test")}}
    (folder / "dataset.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/rsvqa-lr.zip"))
    parser.add_argument("--out", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.out), indent=2))


if __name__ == "__main__":
    main()
