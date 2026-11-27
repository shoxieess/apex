"""Fetch only inference assets; no training or local VLM weights."""
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
for repo, folder in [
    ("IDEA-Research/grounding-dino-base", "models-grounding-dino-base"),
    ("facebook/sam-vit-base", "models-sam-vit-base"),
]:
    print(f"Downloading {repo}", flush=True)
    snapshot_download(repo, local_dir=ROOT / "models" / folder,
                      allow_patterns=["*.json", "*.txt", "*.safetensors"], max_workers=3)
