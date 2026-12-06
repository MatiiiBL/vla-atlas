"""JPEG encode/decode for rendered frames (kept free of simulator imports, so DataLoader workers start fast)."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

QUALITY = 95


def encode(img: np.ndarray, quality: int = QUALITY) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def decode(buf: bytes | memoryview) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(bytes(buf))).convert("RGB"))
