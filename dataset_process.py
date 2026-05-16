"""Dataset preprocessing helpers."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .image_ops import IMAGE_SUFFIXES, image_files, paired_random_augment, read_rgb


def compute_mean_std(images_dir: str | Path, max_samples: int | None = None) -> tuple[list[float], list[float]]:
    """Compute RGB channel mean/std in [0, 1] for all or sampled images."""
    files = image_files(images_dir)
    if max_samples is not None and len(files) > max_samples:
        indices = np.linspace(0, len(files) - 1, max_samples, dtype=int)
        files = [files[i] for i in indices]

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for path in tqdm(files, desc=f"mean/std {Path(images_dir).name}"):
        flat = read_rgb(path).reshape(-1, 3)
        channel_sum += flat.sum(axis=0)
        channel_sq_sum += (flat * flat).sum(axis=0)
        pixel_count += flat.shape[0]

    mean = channel_sum / pixel_count
    variance = channel_sq_sum / pixel_count - mean * mean
    std = np.sqrt(np.maximum(variance, 1e-12))
    return mean.tolist(), std.tolist()


def split_image(image: np.ndarray, patch_size: int = 256, stride: int | None = None, cover_edges: bool = True) -> list[np.ndarray]:
    """Split an HxW or HxWxC image into patches.

    When ``cover_edges`` is true, the last row/column patches are included even
    when the image size is not exactly divisible by ``stride``.
    """
    stride = stride or patch_size
    h, w = image.shape[:2]

    def starts(length: int) -> list[int]:
        if length <= patch_size:
            return [0]
        values = list(range(0, length - patch_size + 1, stride))
        last = length - patch_size
        if cover_edges and values[-1] != last:
            values.append(last)
        return values

    return [image[y : y + patch_size, x : x + patch_size].copy() for y in starts(h) for x in starts(w)]


def image_shuffle(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Backward-compatible name for paired random augmentation."""
    return paired_random_augment(*arrays)


def copy_split_dataset(
    src_root: str | Path,
    dst_root: str | Path,
    train_ratio: float = 0.8,
    seed: int = 42,
    subdirs: tuple[str, str, str] = ("t1", "t2", "label"),
) -> None:
    """Copy a flat paired dataset into train/val folders.

    The helper assumes all subdirectories share filename stems and preserves the
    original filenames while copying.
    """
    src_root = Path(src_root)
    dst_root = Path(dst_root)
    ids = [p.stem for p in image_files(src_root / subdirs[0])]
    random.Random(seed).shuffle(ids)
    cut = int(len(ids) * train_ratio)
    split_ids = {"train": ids[:cut], "val": ids[cut:]}

    for split, stems in split_ids.items():
        for sub in subdirs:
            (dst_root / split / sub).mkdir(parents=True, exist_ok=True)
        for stem in stems:
            for sub in subdirs:
                matches = [p for p in (src_root / sub).glob(f"{stem}.*") if p.suffix.lower() in IMAGE_SUFFIXES]
                if matches:
                    shutil.copy2(sorted(matches)[0], dst_root / split / sub / sorted(matches)[0].name)
