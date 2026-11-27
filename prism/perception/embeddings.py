"""OpenCLIP image and text embedder for semantic search and zero-shot scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image


class ClipEmbedder:
    model_name = "openclip-vit-b-32"

    def __init__(self, arch: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.model.eval()

    def encode_image(self, path: Path | str) -> np.ndarray:
        with Image.open(path) as im:
            tensor = self.preprocess(im.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy()[0].astype(np.float32)

    def encode_text(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(texts).to(self.device)
        with torch.no_grad():
            feat = self.model.encode_text(tokens)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().astype(np.float32)
