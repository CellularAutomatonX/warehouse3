"""Dataset loading utilities for paired binary change detection."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import get_layout
from .dataset_process import compute_mean_std
from .image_ops import find_image_by_stem, image_stems, normalize_rgb, paired_random_augment, read_binary_mask, read_rgb


class BasicDataset(Dataset):
    """Paired T1/T2 image dataset with a binary change mask."""

    def __init__(
        self,
        t1_images_dir: str | Path,
        t2_images_dir: str | Path,
        labels_dir: str | Path,
        train: bool,
        t1_mean: list[float],
        t1_std: list[float],
        t2_mean: list[float],
        t2_std: list[float],
    ) -> None:
        self.t1_images_dir = Path(t1_images_dir)
        self.t2_images_dir = Path(t2_images_dir)
        self.labels_dir = Path(labels_dir)
        self.train = train

        t1_ids = set(image_stems(self.t1_images_dir))
        t2_ids = set(image_stems(self.t2_images_dir))
        label_ids = set(image_stems(self.labels_dir))
        self.ids = sorted(t1_ids & t2_ids & label_ids)
        if not self.ids:
            raise RuntimeError(f"No matched image triplets found under {self.t1_images_dir}, {self.t2_images_dir}, {self.labels_dir}")

        missing_t2 = sorted(t1_ids - t2_ids)[:5]
        missing_label = sorted(t1_ids - label_ids)[:5]
        if missing_t2 or missing_label:
            logging.warning("Some T1 images do not have paired files. missing_t2=%s missing_label=%s", missing_t2, missing_label)

        self.t1_mean = np.asarray(t1_mean, dtype=np.float32).reshape(1, 1, 3)
        self.t1_std = np.asarray(t1_std, dtype=np.float32).reshape(1, 1, 3)
        self.t2_mean = np.asarray(t2_mean, dtype=np.float32).reshape(1, 1, 3)
        self.t2_std = np.asarray(t2_std, dtype=np.float32).reshape(1, 1, 3)
        logging.info("Created dataset with %d matched examples", len(self.ids))

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def label_preprocess(cls, label: np.ndarray) -> np.ndarray:
        """Backward-compatible label binarization helper."""
        return (label != 0).astype(np.float32)

    @classmethod
    def load(cls, filename: str | Path) -> np.ndarray:
        """Backward-compatible raw image loader."""
        with Image.open(filename) as img:
            return np.asarray(img)

    def __getitem__(self, idx: int):
        name = self.ids[idx]
        t1 = read_rgb(find_image_by_stem(self.t1_images_dir, name))
        t2 = read_rgb(find_image_by_stem(self.t2_images_dir, name))
        label = read_binary_mask(find_image_by_stem(self.labels_dir, name))

        if self.train:
            t1, t2, label = paired_random_augment(t1, t2, label)

        t1 = normalize_rgb(t1, self.t1_mean, self.t1_std)
        t2 = normalize_rgb(t2, self.t2_mean, self.t2_std)
        return torch.from_numpy(t1), torch.from_numpy(t2), torch.from_numpy(label.copy()).float(), name


def compute_train_stats(dataset_root: str | Path, layout: str, max_samples: int | None = 500) -> dict[str, list[float]]:
    """Compute normalization stats from the training split."""
    root = Path(dataset_root)
    layout_cfg = get_layout(layout)
    train_t1, train_t2, _ = layout_cfg.paths(root, "train")
    t1_mean, t1_std = compute_mean_std(train_t1, max_samples=max_samples)
    t2_mean, t2_std = compute_mean_std(train_t2, max_samples=max_samples)
    return {"t1_mean": t1_mean, "t1_std": t1_std, "t2_mean": t2_mean, "t2_std": t2_std}


def build_change_dataset(
    dataset_root: str | Path,
    layout: str,
    split: str,
    train: bool,
    stats: dict[str, list[float]],
) -> BasicDataset:
    """Build one train/val/test dataset from a registered layout."""
    t1_dir, t2_dir, label_dir = get_layout(layout).paths(dataset_root, split)
    return BasicDataset(t1_dir, t2_dir, label_dir, train=train, **stats)


def build_train_val_datasets(
    dataset_root: str | Path,
    layout: str,
    max_stat_samples: int | None = 500,
) -> tuple[BasicDataset, BasicDataset, dict[str, list[float]]]:
    """Build train/validation datasets and shared normalization stats."""
    stats = compute_train_stats(dataset_root, layout, max_samples=max_stat_samples)
    train_dataset = build_change_dataset(dataset_root, layout, "train", train=True, stats=stats)
    val_dataset = build_change_dataset(dataset_root, layout, "val", train=False, stats=stats)
    return train_dataset, val_dataset, stats


def build_eval_dataset(
    dataset_root: str | Path,
    layout: str,
    split: str = "val",
    max_stat_samples: int | None = 500,
) -> BasicDataset:
    """Build a validation/test dataset using train-split normalization stats."""
    stats = compute_train_stats(dataset_root, layout, max_samples=max_stat_samples)
    return build_change_dataset(dataset_root, layout, split, train=False, stats=stats)
