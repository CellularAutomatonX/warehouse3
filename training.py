"""Training, evaluation, and checkpoint helpers."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Callable

import torch
from tqdm import tqdm

from .metrics import BinaryMetricMeter
from .path_hyperparameter import ph


def save_model(model: torch.nn.Module, path: str | Path, epoch: int, mode: str, optimizer: torch.optim.Optimizer | None = None) -> Path:
    """Save a checkpoint or best-model state dict and return the created path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if mode == "checkpoint":
        if optimizer is None:
            raise ValueError("optimizer is required when mode='checkpoint'")
        out_path = path / f"checkpoint_epoch{epoch}.pth"
        torch.save({"net": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch}, out_path)
    else:
        out_path = path / f"best_{mode}_epoch{epoch}.pth"
        torch.save(model.state_dict(), out_path)
    return out_path


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str | Path | bool, device: torch.device, optimizer: torch.optim.Optimizer | None = None) -> None:
    """Load either a full checkpoint dict or a raw state_dict."""
    if not checkpoint_path:
        return
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "net" in checkpoint:
        model.load_state_dict(checkpoint["net"], strict=False)
        if optimizer is not None and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
    else:
        model.load_state_dict(checkpoint, strict=False)
    logging.info("Loaded checkpoint from %s", checkpoint_path)


def move_batch_to_device(batch, device: torch.device):
    img1, img2, labels, names = batch
    return img1.float().to(device, non_blocking=True), img2.float().to(device, non_blocking=True), labels.float().to(device, non_blocking=True), names


def _autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.cuda.amp.autocast()
    return nullcontext()


def train_one_epoch(
    net: torch.nn.Module,
    dataloader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    criterion: Callable,
    scaler=None,
    epoch: int = 0,
    warmup_lr=None,
    total_step: int = 0,
    max_norm: float | None = None,
) -> tuple[float, int]:
    """Run one training epoch."""
    net.train()
    running_loss = 0.0
    max_norm = ph.max_norm if max_norm is None else max_norm
    use_amp = scaler is not None and device.type == "cuda" and ph.amp

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [train]")
    for batch in pbar:
        total_step += 1
        if warmup_lr is not None and total_step < len(warmup_lr):
            for group in optimizer.param_groups:
                group["lr"] = float(warmup_lr[total_step])

        img1, img2, labels, _ = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with _autocast_context(device, use_amp):
            loss = sum(criterion(net(img1, img2), labels))

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm)
            optimizer.step()

        running_loss += float(loss.item())
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return running_loss / max(len(dataloader), 1), total_step


@torch.no_grad()
def evaluate(net: torch.nn.Module, dataloader, device: torch.device, criterion: Callable, epoch: int = 0) -> tuple[float, dict[str, float]]:
    """Evaluate one epoch and return loss plus streaming metrics."""
    net.eval()
    running_loss = 0.0
    metrics = BinaryMetricMeter()

    for batch in tqdm(dataloader, desc=f"Epoch {epoch} [val]"):
        img1, img2, labels, _ = move_batch_to_device(batch, device)
        preds = net(img1, img2)
        running_loss += float(sum(criterion(preds, labels)).item())
        metrics.update(torch.sigmoid(preds[0]), labels.unsqueeze(1))
    return running_loss / max(len(dataloader), 1), metrics.compute()


def maybe_reduce_lr(optimizer: torch.optim.Optimizer, current_lr: float, non_improved_epoch: int, patience: int, factor: float) -> tuple[float, int]:
    """Reduce LR after a patience window without improvement."""
    if non_improved_epoch < patience:
        return current_lr, non_improved_epoch
    current_lr *= factor
    for group in optimizer.param_groups:
        group["lr"] = current_lr
    logging.info("Learning rate reduced to %.6g", current_lr)
    return current_lr, 0
