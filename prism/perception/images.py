"""Deterministic objective image analysis: hashing, EXIF, color, brightness, sharpness."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ExifTags, Image

from prism.core.schemas import Asset, ObjectiveMetrics

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_exif(img: Image.Image) -> dict[str, Any]:
    raw = img.getexif()
    if not raw:
        return {}
    keep = {"Make", "Model", "LensModel", "DateTimeOriginal", "ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength"}
    out: dict[str, Any] = {}
    for tag_id, val in raw.items():
        name = ExifTags.TAGS.get(tag_id, str(tag_id))
        if name in keep:
            out[name] = str(val) if not isinstance(val, (int, float, str)) else val
    return out


def compute_objective_metrics(img: Image.Image) -> ObjectiveMetrics:
    w, h = img.size
    if w > h:
        orientation = "landscape"
    elif h > w:
        orientation = "portrait"
    else:
        orientation = "square"

    # Downscale to max 512px for fast, consistent pixel metrics
    thumb = img.convert("RGB")
    thumb.thumbnail((512, 512))
    arr = np.asarray(thumb, dtype=np.float32) / 255.0

    # Perceived luminance (Rec. 709)
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    brightness_mean = float(lum.mean())
    contrast_std = float(lum.std())

    # Warmth: normalized red minus blue balance
    warmth_score = float((arr[:, :, 0] - arr[:, :, 2]).mean())

    # Discrete 2D Laplacian variance as a sharpness proxy
    lap = (
        -4.0 * lum[1:-1, 1:-1]
        + lum[:-2, 1:-1]
        + lum[2:, 1:-1]
        + lum[1:-1, :-2]
        + lum[1:-1, 2:]
    )
    sharpness_laplacian = float(lap.var())

    return ObjectiveMetrics(
        width=w,
        height=h,
        orientation=orientation,
        aspect_ratio=round(w / max(h, 1), 3),
        brightness_mean=round(brightness_mean, 4),
        contrast_std=round(contrast_std, 4),
        warmth_score=round(warmth_score, 4),
        sharpness_laplacian=round(sharpness_laplacian, 6),
    )


def inspect_image(
    path: Path,
    *,
    asset_id: str,
    rel_path: str,
    camera: str | None = None,
    gold_category: str | None = None,
    split: str | None = None,
) -> Asset:
    with Image.open(path) as img:
        exif = extract_exif(img)
        metrics = compute_objective_metrics(img)
    return Asset(
        id=asset_id,
        rel_path=rel_path,
        sha256=sha256_file(path),
        camera=camera,
        gold_category=gold_category,
        split=split,
        exif=exif,
        metrics=metrics,
    )
