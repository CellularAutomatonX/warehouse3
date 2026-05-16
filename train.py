"""Train the refactored net1 model.

Examples
--------
python train.py --dataset LEVIRRRR --dataset-root ./LEVIRRRR --layout levir
python train.py --dataset GZ_CDD --dataset-root ./GZ_CDD --layout cdd
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader

from models import net1
from utils.config import DATASET_LAYOUTS, resolve_dataset_root
from utils.data_loading import build_train_val_datasets
from utils.losses import FCCDN_loss_without_seg
from utils.path_hyperparameter import ph
from utils.training import evaluate, load_checkpoint, maybe_reduce_lr, save_model, train_one_epoch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set common random seeds for reproducible experiments."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def build_dataloaders(args: argparse.Namespace, device: torch.device):
    train_dataset, val_dataset, stats = build_train_val_datasets(args.dataset_root, args.layout, args.max_stat_samples)
    loader_args = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=args.drop_last, batch_size=args.batch_size, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, drop_last=False, batch_size=args.batch_size * args.inference_ratio, **loader_args)
    return train_loader, val_loader, stats


def train_net(args: argparse.Namespace) -> None:
    set_seed(args.seed, deterministic=not args.fast_benchmark)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    logging.info("Using device: %s", device)

    train_loader, val_loader, stats = build_dataloaders(args, device)
    logging.info("Train batches=%d Val batches=%d", len(train_loader), len(val_loader))
    logging.info("Normalization stats: %s", stats)

    net = net1().to(device)
    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    load_checkpoint(net, args.load, device, optimizer=optimizer)

    warmup_lr = np.linspace(1e-7, args.lr, max(args.warmup_steps, 2)) if args.warmup_steps > 0 else None
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and ph.amp))

    checkpoint_dir = Path(args.output_dir) / f"{args.dataset}_checkpoint"
    best_dir = Path(args.output_dir) / f"{args.dataset}_best_f1score_model"
    best_f1 = 0.0
    total_step = 0
    current_lr = args.lr
    non_improved_epoch = 0

    for epoch in range(args.epochs):
        train_loss, total_step = train_one_epoch(
            net,
            train_loader,
            device,
            optimizer,
            FCCDN_loss_without_seg,
            scaler=scaler,
            epoch=epoch,
            warmup_lr=warmup_lr,
            total_step=total_step,
            max_norm=args.max_norm,
        )
        logging.info("Epoch %d train loss: %.4f", epoch, train_loss)

        if epoch >= args.evaluate_epoch:
            val_loss, metrics = evaluate(net, val_loader, device, FCCDN_loss_without_seg, epoch=epoch)
            logging.info("Epoch %d val loss: %.4f metrics: %s", epoch, val_loss, metrics)

            if metrics["f1score"] > best_f1:
                best_f1 = metrics["f1score"]
                non_improved_epoch = 0
                saved = save_model(net, best_dir, epoch, "f1score")
                logging.info("Best F1 updated to %.4f; saved %s", best_f1, saved)
            else:
                non_improved_epoch += 1
                current_lr, non_improved_epoch = maybe_reduce_lr(optimizer, current_lr, non_improved_epoch, args.patience, args.factor)

        if args.save_checkpoint and (epoch + 1) % args.save_interval == 0:
            saved = save_model(net, checkpoint_dir, epoch, "checkpoint", optimizer)
            logging.info("Saved checkpoint: %s", saved)

    logging.info("Training complete. Best F1: %.4f", best_f1)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train net1 for binary change detection")
    parser.add_argument("--dataset", default=ph.dataset_name)
    parser.add_argument("--dataset-root", default=None, help="Path to dataset root; defaults to ./<dataset>")
    parser.add_argument("--layout", choices=sorted(DATASET_LAYOUTS), default="levir")
    parser.add_argument("--epochs", type=int, default=ph.epochs)
    parser.add_argument("--batch-size", type=int, default=ph.batch_size)
    parser.add_argument("--inference-ratio", type=int, default=ph.inference_ratio)
    parser.add_argument("--lr", type=float, default=ph.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=ph.weight_decay)
    parser.add_argument("--evaluate-epoch", type=int, default=ph.evaluate_epoch)
    parser.add_argument("--save-interval", type=int, default=ph.save_interval)
    parser.add_argument("--save-checkpoint", action=argparse.BooleanOptionalAction, default=ph.save_checkpoint)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--load", default=ph.load)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=ph.random_seed)
    parser.add_argument("--max-stat-samples", type=int, default=500)
    parser.add_argument("--warmup-steps", type=int, default=ph.warm_up_step)
    parser.add_argument("--max-norm", type=float, default=ph.max_norm)
    parser.add_argument("--drop-last", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--patience", type=int, default=ph.patience)
    parser.add_argument("--factor", type=float, default=ph.factor)
    parser.add_argument("--fast-benchmark", action="store_true", help="Enable cuDNN benchmark at the cost of strict reproducibility")
    args = parser.parse_args(argv)
    args.dataset_root = resolve_dataset_root(args.dataset_root, args.dataset)
    if args.load in ("False", "false", "None", "none", ""):
        args.load = False
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        train_net(parse_args())
    except KeyboardInterrupt:
        logging.info("Interrupted")
        sys.exit(0)
