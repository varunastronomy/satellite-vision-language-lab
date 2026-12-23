<!-- PORTFOLIO_VISUAL_START -->
<p align="center">
  <img src="assets/portfolio-header.gif" width="960" alt="Satellite Vision-Language Lab · Four CPU pilots covering questions, grounding, change captions, and search.">
</p>
<!-- PORTFOLIO_VISUAL_END -->

# Satellite Vision-Language Lab

Four CPU-runnable pilots using a small vision-language model and real satellite imagery. The experiments cover question answering, spatial grounding, temporal captions, and text-guided search. Each includes per-example predictions or rankings and reference labels.

| Pilot | What it does | Run evidence |
| --- | --- | --- |
| **Satellite spatial VQA** | Fine-tunes rank-4 LoRA on 24 RSVQA-LR questions over four updates. Compares the base and tuned model on 24 held-out questions from 12 images and repeats the test with shuffled images. | [QA records](evidence/vqa.json) · [Data split](evidence/rsvqa-split.json) |
| **Text-guided building grounding** | Chooses between two marked building candidates on SpaceNet 7 imagery, then returns the selected bounding box in pixel coordinates. | [Prompts, predictions and boxes](evidence/grounding.json) |
| **Before-and-after change captions** | Uses a model-predicted increase/decrease label to produce a directional caption. Reverses each pair as a control and derives references from annotated footprint counts. | [Captions and reference counts](evidence/captions.json) |
| **Text-to-satellite image search** | Reranks small labeled galleries of held-out Sentinel-2 tiles using the frozen model. Reports top-ranked relevance and nDCG per query. | [Queries and rankings](evidence/retrieval.json) |

[SpaceNet 7 satellite crops with two marked building candidates and a before-and-after pair](examples/preview.webp)

## Pilot results

- **VQA** · 10/24 for the base model, the fitted adapter, and the adapter with shuffled images. This run showed no accuracy gain or measured sensitivity to the image swap.
- **Grounding** · 4/6 correct across three sites with two supplied candidates per image.
- **Change captions** · 3/6 correct across three time pairs and their reversed counterparts.
- **Image search** · 2/4 queries returned a relevant tile first, with mean nDCG@5 of 0.682. Galleries contained 3–7 tiles.

## Reproduce the pilots

Use Python 3.12 in a virtual environment. The initial download is about 500 MB.

```bash
python -m pip install -r requirements.txt
python fetch.py
python -m spatial_vqa.data
python vqa_retrieval.py
python spatial_tasks.py
```

The VQA data pipeline verifies each tile checksum and produces deterministic, image-disjoint splits. The checked-in SpaceNet examples can be scored directly. Rebuilding those crops from extracted SpaceNet 7 data uses `python spatial_tasks.py --spacenet /path/to/extracted/sites` and additionally requires Rasterio and Shapely.

## Scope

The RSVQA-LR evaluation uses a small custom split. Grounding is restricted to supplied boxes, captions to a more/fewer template, and retrieval to labeled galleries. These experiments use optical imagery. See [data sources and image credits](DATA_SOURCES.md).
