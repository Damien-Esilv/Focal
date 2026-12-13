"""Shared test helpers (local synthetic images and normalized embedding vectors)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def make_synthetic_jpeg(path: Path, size: tuple[int, int] = (320, 240), color: tuple[int, int, int] = (180, 120, 90)) -> None:
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG", quality=95)


def unit_vec(idx: int, blend_idx: int | None = None, blend_w: float = 0.0) -> np.ndarray:
    v = np.zeros(512, dtype=np.float32)
    v[idx] = 1.0
    if blend_idx is not None and blend_w > 0:
        v[blend_idx] = blend_w
    return (v / np.linalg.norm(v)).astype(np.float32)
