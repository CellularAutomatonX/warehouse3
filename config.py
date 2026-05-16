"""Project-level configuration shared by training and inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SplitLayout:
    t1: str
    t2: str
    label: str


@dataclass(frozen=True)
class DatasetLayout:
    train: SplitLayout
    val: SplitLayout
    test: SplitLayout | None = None

    def paths(self, root: str | Path, split: str) -> tuple[Path, Path, Path]:
        root = Path(root)
        if split == "train":
            layout = self.train
        elif split == "val":
            layout = self.val
        elif split == "test":
            layout = self.test or self.val
        else:
            raise ValueError(f"Unsupported split: {split!r}")
        return root / layout.t1, root / layout.t2, root / layout.label


DATASET_LAYOUTS: dict[str, DatasetLayout] = {
    "levir": DatasetLayout(
        train=SplitLayout("train/t1", "train/t2", "train/label"),
        val=SplitLayout("val/t1", "val/t2", "val/label"),
        test=SplitLayout("test/t1", "test/t2", "test/label"),
    ),
    "cdd": DatasetLayout(
        train=SplitLayout("train/A", "train/B", "train/OUT"),
        # The common CDD/GZ_CDD layout uses test folders as the evaluation split.
        val=SplitLayout("test/A", "test/B", "test/OUT"),
        test=SplitLayout("test/A", "test/B", "test/OUT"),
    ),
}


def resolve_dataset_root(dataset_root: str | None, dataset_name: str) -> Path:
    """Resolve CLI dataset root with the original repo's ./<dataset> default."""
    return Path(dataset_root) if dataset_root else Path(f"./{dataset_name}")


def get_layout(name: str) -> DatasetLayout:
    try:
        return DATASET_LAYOUTS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(DATASET_LAYOUTS))
        raise ValueError(f"Unknown layout {name!r}; available layouts: {choices}") from exc
