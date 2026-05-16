"""Feature-map visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _get_log_root(module_name: str) -> Path:
    try:
        from utils.path_hyperparameter import ph

        root = Path(getattr(ph, "log_path", "runs/vis"))
    except Exception:
        root = Path("runs/vis")
    out_dir = root / module_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _names(img_name, batch_size: int) -> list[str]:
    if isinstance(img_name, (list, tuple)):
        names = [str(x) for x in img_name]
    else:
        names = [str(img_name or f"img_{i}") for i in range(batch_size)]
    if len(names) < batch_size:
        names += [f"img_{i}" for i in range(len(names), batch_size)]
    return names[:batch_size]


def _target_size(height: int, width: int) -> tuple[int, int]:
    try:
        from utils.path_hyperparameter import ph

        patch_size = int(getattr(ph, "patch_size", 0))
        if patch_size > 0:
            return patch_size, patch_size
    except Exception:
        pass
    return height, width


def _normalize01(x: np.ndarray) -> np.ndarray:
    x_min = float(x.min())
    x_max = float(x.max())
    if x_max <= x_min:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - x_min) / (x_max - x_min)).clip(0, 1)


def _save_gray(array01: np.ndarray, path: Path) -> None:
    Image.fromarray((array01 * 255).astype(np.uint8)).save(path)


def log_feature(
    log_list: Iterable[torch.Tensor],
    module_name: str,
    feature_name_list: list[str],
    img_name=None,
    module_output: bool = True,
    labels: torch.Tensor | None = None,
) -> None:
    """Save compact grayscale feature visualizations.

    This keeps the old function signature but removes the hard dependency on cv2.
    """
    base_dir = _get_log_root(module_name)

    for tensor, feature_name in zip(log_list, feature_name_list):
        if not isinstance(tensor, torch.Tensor) or tensor.dim() != 4:
            continue

        tensor = tensor.detach().float().cpu()
        b, c, h, w = tensor.shape
        names = _names(img_name, b)
        tgt_size = _target_size(h, w)

        if module_output:
            vis = tensor.mean(dim=1, keepdim=True)
        else:
            vis = torch.sigmoid(tensor[:, :1])

        vis = F.interpolate(vis, size=tgt_size, mode="bilinear", align_corners=False).squeeze(1).numpy()
        out_dir = base_dir / feature_name if module_output else base_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        for i in range(b):
            suffix = "jpg" if module_output else "png"
            name = f"{names[i]}.{suffix}" if module_output else f"{names[i]}_{feature_name}.png"
            _save_gray(_normalize01(vis[i]), out_dir / name)
