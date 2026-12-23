"""Fetch the exact public checkpoint and data snapshot used in the pilots."""
from huggingface_hub import hf_hub_download, snapshot_download


def main():
    snapshot_download(
        repo_id="HuggingFaceTB/SmolVLM-256M-Instruct",
        revision="d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
        local_dir="data/model",
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
    )
    hf_hub_download(
        repo_id="isp-uv-es/rsvqa-lr-taco",
        repo_type="dataset",
        filename="rsvqa-lr.zip",
        revision="66e203bd9ba1cb113f0cef51211cc8ffcc669efb",
        local_dir="data/raw",
    )


if __name__ == "__main__":
    main()
