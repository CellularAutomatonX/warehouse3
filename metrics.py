"""Streaming binary segmentation/change-detection metrics."""

from __future__ import annotations

import torch


class BinaryMetricMeter:
    """Accumulate confusion-matrix counts without storing all predictions."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self.tp = 0.0
        self.tn = 0.0
        self.fp = 0.0
        self.fn = 0.0

    @staticmethod
    def _prepare(pred: torch.Tensor, target: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
        pred = (pred.detach() >= threshold).bool()
        target = target.detach().bool()
        if pred.ndim == 4 and pred.shape[1] == 1:
            pred = pred.squeeze(1)
        if target.ndim == 4 and target.shape[1] == 1:
            target = target.squeeze(1)
        if pred.shape[-2:] != target.shape[-2:]:
            target = torch.nn.functional.interpolate(target.float().unsqueeze(1), size=pred.shape[-2:], mode="nearest").squeeze(1).bool()
        return pred.cpu(), target.cpu()

    def update(self, pred_prob: torch.Tensor, target: torch.Tensor) -> None:
        pred, target = self._prepare(pred_prob, target, self.threshold)
        self.tp += float((pred & target).sum().item())
        self.tn += float((~pred & ~target).sum().item())
        self.fp += float((pred & ~target).sum().item())
        self.fn += float((~pred & target).sum().item())

    def compute(self) -> dict[str, float]:
        eps = 1e-8
        total = self.tp + self.tn + self.fp + self.fn
        accuracy = (self.tp + self.tn) / (total + eps)
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1score": f1, "iou": iou}


def binary_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    """Compute binary metrics for one tensor pair."""
    meter = BinaryMetricMeter(threshold=threshold)
    meter.update(pred, target)
    return meter.compute()


# Backward-compatible alias used by the previous refactor.
MetricAverager = BinaryMetricMeter
