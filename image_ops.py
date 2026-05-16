"""Shared image I/O, normalization, and augmentation helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def image_files(directory: str | Path) -> list[Path]:
    """Return supported image files under a directory, sorted by name."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith("."))


def image_stems(directory: str | Path) -> list[str]:
    """Return supported image file stems under a directory."""
    return [p.stem for p in image_files(directory)]


def find_image_by_stem(directory: str | Path, stem: str) -> Path:
    """Find an image by filename stem regardless of extension."""
    root = Path(directory)
    matches = [p for p in root.glob(f"{stem}.*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    if not matches:
        raise FileNotFoundError(f"Cannot find image with stem '{stem}' under {root}")
    return sorted(matches)[0]


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as float32 RGB in the [0, 1] range."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def read_binary_mask(path: str | Path) -> np.ndarray:
    """Read a label image as a float32 binary mask with values 0/1."""
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.float32)
    return (arr > 0).astype(np.float32)


def normalize_rgb(image: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Normalize an HWC RGB image and return CHW float32."""
    return ((image - mean) / np.maximum(std, 1e-6)).transpose(2, 0, 1).astype(np.float32)


def paired_random_augment(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Apply the same random flip/rotation to all paired arrays."""
    outputs = [a.copy() for a in arrays]
    if random.random() < 0.5:
        outputs = [a[:, ::-1].copy() for a in outputs]
    if random.random() < 0.5:
        outputs = [a[::-1].copy() for a in outputs]
    if random.random() < 0.5:
        k = random.randint(1, 3)
        outputs = [np.rot90(a, k).copy() for a in outputs]
    return tuple(outputs)


def save_binary_mask(probability, path: str | Path, threshold: float = 0.5) -> None:
    """Save a probability/logit-like tensor or array as a binary PNG mask."""
    arr = probability
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr).squeeze()
    arr = (arr >= threshold).astype(np.uint8) * 255
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
