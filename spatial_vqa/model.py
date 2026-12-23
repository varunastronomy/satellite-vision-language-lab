"""Frozen SmolVLM visual features and lightweight decoder LoRA."""
import hashlib
import json
from math import sqrt
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from transformers import AutoModelForImageTextToText, AutoTokenizer

LETTERS = "ABCDE"


class LowRankLinear(nn.Module):
    """Keep the pretrained linear projection frozen and train a low-rank update."""

    def __init__(self, weight, rank):
        super().__init__()
        self.base = weight.requires_grad_(False)
        self.down = nn.Linear(weight.in_features, rank, bias=False)
        self.up = nn.Linear(rank, weight.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = 2.0

    def forward(self, inputs):
        return self.base(inputs) + self.scale * self.up(self.down(inputs))


class SatelliteVLM:
    def __init__(self, model_path, image_size=256, threads=2):
        torch.set_num_threads(threads)
        self.model_path = Path(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, local_files_only=True, dtype=torch.float32,
            attn_implementation="sdpa",
        ).eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        model_config = self.model.config
        self.image_size = image_size
        stride = model_config.scale_factor * model_config.vision_config.patch_size
        if image_size <= 0 or image_size > model_config.vision_config.image_size or image_size % stride:
            raise ValueError(f"Image side must be a positive multiple of {stride} within the checkpoint input size")
        self.image_tokens = (image_size // stride) ** 2
        self.letters = []
        for letter in LETTERS:
            ids = self.tokenizer.encode(" " + letter, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Expected one token for choice {letter}: {ids}")
            self.letters.append(ids[0])
        self.letters = torch.tensor(self.letters, dtype=torch.long)
        self.adapters = {}

    @torch.no_grad()
    def vision(self, paths):
        tensors = []
        for path in paths:
            with Image.open(path) as img:
                rgb = ImageOps.pad(img.convert("RGB"), (self.image_size, self.image_size),
                                   method=Image.Resampling.BICUBIC, color=(127, 127, 127))
                values = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0
                tensors.append(torch.from_numpy(values))
        pixels = torch.stack(tensors)[:, None]
        features = self.model.get_image_features(pixels, return_dict=True).pooler_output
        if features.shape[:2] != (len(paths), self.image_tokens):
            raise ValueError(f"Unexpected visual feature shape {features.shape}")
        return features

    def encode(self, question, options, image=True):
        options_text = " ".join(f"{letter}. {option}" for letter, option in zip(LETTERS, options))
        detail = f"{question}\nChoices: {options_text}\nAnswer with the option letter."
        image_tokens = "<fake_token_around_image><global-img>" + "<image>" * self.image_tokens
        image_tokens += "<fake_token_around_image>"
        prefix = "<|im_start|>User:" + (image_tokens if image else " ")
        ids = self.tokenizer.encode(prefix + detail + "<end_of_utterance>\nAssistant:", add_special_tokens=False)
        if ids.count(self.model.config.image_token_id) != (self.image_tokens if image else 0):
            raise ValueError("Prompt visual token count mismatch")
        return ids

    def logits(self, token_ids, options_count, features=None):
        width = max(len(row) for row in token_ids)
        inputs = torch.full((len(token_ids), width), self.tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(inputs)
        for index, row in enumerate(token_ids):
            inputs[index, -len(row):] = torch.tensor(row, dtype=torch.long)
            mask[index, -len(row):] = 1
        states = self.model.model(
            input_ids=inputs, attention_mask=mask, image_hidden_states=features,
            use_cache=False, return_dict=True,
        ).last_hidden_state[:, -1]
        candidates = self.model.lm_head.weight.index_select(0, self.letters)
        logits = states @ candidates.T
        available = torch.arange(len(LETTERS))[None] < torch.tensor(options_count)[:, None]
        return logits.masked_fill(~available, -torch.inf)

    def apply_lora(self, rank=8, last_layers=4):
        layers = self.model.model.text_model.layers
        if self.adapters or not (1 <= last_layers <= len(layers)) or rank < 1:
            raise ValueError("Invalid adapter configuration")
        for index in range(len(layers) - last_layers, len(layers)):
            attention = layers[index].self_attn
            for key in ("q_proj", "v_proj"):
                original = getattr(attention, key)
                adapter = LowRankLinear(original, rank)
                setattr(attention, key, adapter)
                self.adapters[f"{index}.{key}"] = adapter

    def adapter_state(self):
        return {f"{name}.{part}": getattr(layer, part).weight.detach().cpu()
                for name, layer in self.adapters.items() for part in ("down", "up")}

    def save_adapter(self, path, rank, layers):
        path = Path(path)
        draft = path.with_suffix(".safetensors.part")
        save_file(self.adapter_state(), draft, metadata={
            "rank": str(rank), "last_layers": str(layers), "image_size": str(self.image_size),
            "base_model": "HuggingFaceTB/SmolVLM-256M-Instruct",
            "base_revision": "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
        })
        draft.replace(path)

    @torch.no_grad()
    def load_adapter(self, path):
        from safetensors import safe_open

        with safe_open(path, framework="pt") as file:
            meta = file.metadata()
        if int(meta["image_size"]) != self.image_size:
            raise ValueError("Adapter image resolution differs from the inference setting")
        self.apply_lora(int(meta["rank"]), int(meta["last_layers"]))
        received = load_file(path)
        expected = self.adapter_state()
        if set(received) != set(expected):
            raise ValueError("Adapter parameter names do not match")
        for name, weights in expected.items():
            if weights.shape != received[name].shape:
                raise ValueError(f"Adapter dimensions differ for {name}")
            weights.copy_(received[name])


def cached_features(engine, paths, target, batch=6):
    target = Path(target)
    manifest = []
    for key, path in sorted(paths.items()):
        with Path(path).open("rb") as reader:
            manifest.append((key, hashlib.file_digest(reader, "sha256").hexdigest()))
    with (engine.model_path / "model.safetensors").open("rb") as source:
        model_sha = hashlib.file_digest(source, "sha256").hexdigest()
    identity = hashlib.sha256(json.dumps([model_sha, engine.image_size, manifest]).encode()).hexdigest()
    key = {name: i for i, (name, _) in enumerate(manifest)}
    cache = target / f"{identity}.safetensors"
    if cache.exists():
        return key, load_file(cache)["image_features"]
    target.mkdir(parents=True, exist_ok=True)
    features = []
    keys = list(key)
    for start in range(0, len(keys), batch):
        features.append(engine.vision([paths[i] for i in keys[start:start+batch]]))
        if start % (batch * 8) == 0 or start + batch >= len(keys):
            print(f"Encoded {min(start+batch,len(keys))}/{len(keys)} Sentinel images", flush=True)
    all_features = torch.cat(features)
    scratch = cache.with_suffix(".safetensors.part")
    save_file({"image_features": all_features}, scratch)
    scratch.replace(cache)
    return key, all_features
