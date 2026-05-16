"""Loss functions for binary change detection."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss for binary masks."""

    def __init__(self, batch: bool = True, eps: float = 1e-5) -> None:
        super().__init__()
        self.batch = batch
        self.eps = eps

    def forward(self, logits_or_probs: torch.Tensor, target: torch.Tensor, from_logits: bool = False) -> torch.Tensor:
        pred = torch.sigmoid(logits_or_probs) if from_logits else logits_or_probs
        target = target.float()
        if pred.ndim == 4 and pred.shape[1] == 1:
            pred = pred.squeeze(1)
        if target.ndim == 4 and target.shape[1] == 1:
            target = target.squeeze(1)

        dims = None if self.batch else tuple(range(1, pred.ndim))
        intersection = torch.sum(pred * target, dim=dims)
        denominator = torch.sum(pred, dim=dims) + torch.sum(target, dim=dims)
        dice = (2.0 * intersection + self.eps) / (denominator + self.eps)
        return 1.0 - dice.mean()


class DiceBCEWithLogitsLoss(nn.Module):
    """Return Dice and BCE losses as separate items, matching the original API."""

    def __init__(self) -> None:
        super().__init__()
        self.dice = DiceLoss(batch=True)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> list[torch.Tensor]:
        logits, labels = align_logits_and_label(logits, labels)
        return [self.dice(logits, labels, from_logits=True), self.bce(logits, labels.float())]


# Keep one stateless criterion instead of creating it on every batch.
_CHANGE_CRITERION = DiceBCEWithLogitsLoss()


def align_logits_and_label(logits: torch.Tensor, label: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Squeeze single-channel logits and resize labels to the logits resolution."""
    if logits.ndim == 4 and logits.shape[1] == 1:
        logits_2d = logits.squeeze(1)
    else:
        logits_2d = logits

    if label.ndim == 3:
        label_4d = label.unsqueeze(1).float()
    elif label.ndim == 4:
        label_4d = label.float()
    else:
        raise ValueError(f"Expected label with 3 or 4 dims, got shape={tuple(label.shape)}")

    target_size = logits_2d.shape[-2:]
    if label_4d.shape[-2:] != target_size:
        label_4d = F.interpolate(label_4d, size=target_size, mode="nearest")

    label_2d = label_4d.squeeze(1) if label_4d.shape[1] == 1 else label_4d
    return logits_2d, label_2d


def FCCDN_loss_without_seg(scores, labels) -> list[torch.Tensor]:
    """Compute change loss and optional lightweight auxiliary segmentation loss.

    ``scores`` is usually the tuple returned by ``net1``:
    ``(change_logits, seg_logits_t1, seg_logits_t2)``.
    """
    if not isinstance(scores, (tuple, list)):
        scores = [scores]
    if not isinstance(labels, (tuple, list)):
        labels = [labels]

    change_label = labels[0]
    seg_label = labels[1] if len(labels) > 1 else labels[0]

    loss_items = _CHANGE_CRITERION(scores[0], change_label)
    if len(scores) >= 3:
        loss_seg1 = _CHANGE_CRITERION(scores[1], seg_label)
        loss_seg2 = _CHANGE_CRITERION(scores[2], seg_label)
        loss_items = [base + 0.2 * (aux1 + aux2) for base, aux1, aux2 in zip(loss_items, loss_seg1, loss_seg2)]
    return loss_items


# Backward-compatible names used by the original repository.
dice_loss = DiceLoss
dice_focal_loss = DiceBCEWithLogitsLoss
DiceFocalLoss = DiceBCEWithLogitsLoss
