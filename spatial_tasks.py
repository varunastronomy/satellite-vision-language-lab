"""Prepare and score marked-object grounding and directional change captions."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from spatial_vqa.model import SatelliteVLM


def prepare(dataset, output):
    import rasterio
    from rasterio.crs import CRS
    from rasterio.warp import transform_geom
    from shapely.geometry import shape

    def read(path):
        with rasterio.open(path) as raster:
            array = raster.read()
            valid = array[3] > 0 if len(array) >= 4 else raster.dataset_mask() != 0
            return array[:3].transpose(1, 2, 0), valid, raster.transform, raster.crs

    def labels(path, transform, crs):
        data = json.loads(path.read_text())
        declared = data.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
        source = CRS.from_user_input(declared)
        boxes = {}
        for row in data["features"]:
            geometry = row.get("geometry")
            if not geometry or row["properties"].get("mask",False) in (True,"true","True"):
                continue
            if source != crs:
                geometry = transform_geom(source,crs,geometry)
            geom = shape(geometry)
            if geom.is_empty:
                continue
            x0, y0, x1, y1 = geom.bounds
            left, top = ~transform * (x0,y1)
            right, bottom = ~transform * (x1,y0)
            boxes[str(row["properties"]["Id"])] = (left,top,right,bottom)
        return boxes

    def midpoint(box):
        l,t,r,b=box
        return (l+r)/2,(t+b)/2

    output.mkdir(parents=True,exist_ok=True)
    record=[]
    names=("L15-1389","L15-1172","L15-0683","L15-0357","L15-1615")
    for prefix in names:
        site=next(dataset.glob(prefix+"*"),None)
        if site is None:
            continue
        images=sorted((site/"images_masked").glob("*.tif"))
        if len(images)<2:
            continue
        pair=(images[0],images[-1])
        before,bvalid,transform,crs=read(pair[0])
        after,avalid,new_transform,new_crs=read(pair[1])
        if crs!=new_crs or not transform.almost_equals(new_transform,precision=0.0001):
            continue
        baseline, current = [labels(site/"labels_match"/(p.stem+"_Buildings.geojson"),transform,crs) for p in pair]
        additions=sorted(set(current)-set(baseline),key=lambda key: -(current[key][2]-current[key][0])*(current[key][3]-current[key][1]))
        for fresh in additions:
            x,y=midpoint(current[fresh])
            size=190
            l=max(0,min(int(x)-size//2,after.shape[1]-size)); t=max(0,min(int(y)-size//2,after.shape[0]-size))
            def crop(a):
                return a[t:t+size,l:l+size]
            if (crop(bvalid)&crop(avalid)).mean()<0.98:
                continue
            def in_crop(box):
                x0,y0,x1,y1=box
                return l+8<x0<x1<l+size-8 and t+8<y0<y1<t+size-8
            before_count=sum(in_crop(box) for box in baseline.values())
            eligible=[key for key,box in current.items() if in_crop(box)]
            if len(eligible)<=before_count or len(eligible)<2:
                continue
            ordered=sorted(eligible,key=lambda key:midpoint(current[key])[0])
            left,right=ordered[0],ordered[-1]
            if midpoint(current[right])[0]-midpoint(current[left])[0] < 30:
                continue
            key=site.name.split("_")[0]
            def rgb(a):
                return Image.fromarray(crop(a)).resize((256,256),Image.Resampling.BICUBIC)
            first,second=rgb(before),rgb(after)
            duo=Image.new("RGB",(256,256))
            duo.paste(first.resize((128,128)),(0,64))
            duo.paste(second.resize((128,128)),(128,64))
            duo.save(output/f"{key}-pair.png")
            marks=second.copy()
            draw=ImageDraw.Draw(marks)
            order=(left,right) if len(record)%2==0 else (right,left)
            boxes={}
            for name,id,color in zip(("red","blue"),order,("#ff332a","#36aaff"),strict=True):
                x0,y0,x1,y1=current[id]
                box=[round((x0-l)*256/size),round((y0-t)*256/size),
                     round((x1-l)*256/size),round((y1-t)*256/size)]
                draw.rectangle(box,outline=color,width=3)
                boxes[name]=box
            marks.save(output/f"{key}-marked.png")
            record.append({"site":site.name,"source_images":[value.name for value in pair],
                           "crop_xywh":[l,t,size,size],"first_count":before_count,"second_count":len(eligible),
                           "left_box": "red" if order[0]==left else "blue",
                           "boxes":boxes,"marked":f"{key}-marked.png","pair":f"{key}-pair.png"})
            break
        if len(record)==3:
            break
    if len(record)<2:
        raise ValueError("Expected at least two independently annotated change pairs")
    (output/"spacenet-examples.json").write_text(json.dumps(record,indent=2)+"\n")


@torch.no_grad()
def run(model, output, evidence):
    rows=json.loads((output/"spacenet-examples.json").read_text())
    engine=SatelliteVLM(model,threads=2)
    grounding, captions = [], []
    caption_question = "Does the right panel contain more or fewer buildings than the left panel?"
    for row in rows:
        marked = engine.vision([output / row["marked"]])
        for direction in ("left", "right"):
            question = f"Which marked building is farther {direction}?"
            options = ("red", "blue") if direction == "left" else ("blue", "red")
            reference = row["left_box"] if direction == "left" else next(
                label for label in options if label != row["left_box"]
            )
            prediction = options[engine.logits([engine.encode(question, options)], [2], marked).argmax(1).item()]
            grounding.append({
                "site": row["site"], "image": row["marked"], "question": question,
                "reference": reference, "prediction": prediction,
                "reference_xyxy": row["boxes"][reference],
                "predicted_xyxy": row["boxes"][prediction],
            })

        pair = output / row["pair"]
        reverse = pair.with_name(pair.stem + "-reversed.png")
        with Image.open(pair) as source:
            swapped = source.copy()
            half = source.width // 2
            swapped.paste(source.crop((half, 0, source.width, source.height)), (0, 0))
            swapped.paste(source.crop((0, 0, half, source.height)), (half, 0))
            swapped.save(reverse)
        images = engine.vision([pair, reverse])
        options = ("more", "fewer")
        choices = engine.logits([engine.encode(caption_question, options)] * 2, [2, 2], images)
        counts = [row["first_count"], row["second_count"]]
        for image, reference, counts_order, index in zip(
            (pair, reverse), options, (counts, counts[::-1]), choices.argmax(1).tolist(), strict=True
        ):
            prediction = options[index]
            captions.append({
                "site": row["site"], "image": image.name, "question": caption_question,
                "reference": reference, "prediction": prediction, "reference_counts": counts_order,
                "caption": f"The right panel shows {prediction} buildings than the left panel.",
            })

    for key, results in (("grounding", grounding), ("captions", captions)):
        scores = {"cases": len(results),
                  "correct": sum(r["prediction"] == r["reference"] for r in results),
                  "results": results}
        (evidence / f"{key}.json").write_text(json.dumps(scores, indent=2) + "\n")
        print(key, scores["correct"], "/", scores["cases"], flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("data/model"))
    parser.add_argument("--examples",type=Path,default=Path("examples"))
    parser.add_argument("--evidence",type=Path,default=Path("evidence"))
    parser.add_argument("--spacenet",type=Path)
    args=parser.parse_args()
    args.evidence.mkdir(parents=True,exist_ok=True)
    if args.spacenet:
        prepare(args.spacenet,args.examples)
    run(args.model,args.examples,args.evidence)


if __name__=="__main__":
    main()
