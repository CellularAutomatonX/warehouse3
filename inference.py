"""Run net1 inference/evaluation on a validation or test split."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import net1
from utils.config import DATASET_LAYOUTS, resolve_dataset_root
from utils.data_loading import build_eval_dataset
from utils.image_ops import save_binary_mask
from utils.metrics import BinaryMetricMeter
from utils.path_hyperparameter import ph
from utils.training import load_checkpoint, move_batch_to_device


@torch.no_grad()
def run_inference(args: argparse.Namespace) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dataset = build_eval_dataset(args.dataset_root, args.layout, args.split, args.max_stat_samples)
    loader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    net = net1().to(device)
    load_checkpoint(net, args.checkpoint, device)
    net.eval()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = BinaryMetricMeter(threshold=args.threshold)

    for batch in tqdm(loader, desc="Inference"):
        img1, img2, labels, names = move_batch_to_device(batch, device)
        change_logits, *_ = net(img1, img2, log=args.log_features, img_name=names, labels=labels)
        prob = torch.sigmoid(change_logits)
        metrics.update(prob, labels.unsqueeze(1))
        if args.save_masks:
            for i, name in enumerate(names):
                save_binary_mask(prob[i], out_dir / f"{name}.png", threshold=args.threshold)

    results = metrics.compute()
    logging.info("Metrics: %s", results)
    return results


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate/run inference with net1")
    parser.add_argument("--dataset", default=ph.dataset_name)
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--layout", choices=sorted(DATASET_LAYOUTS), default="levir")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=ph.batch_size)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", default="./predictions")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--log-features", action="store_true")
    parser.add_argument("--max-stat-samples", type=int, default=500)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    args.dataset_root = resolve_dataset_root(args.dataset_root, args.dataset)
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    run_inference(parse_args())
