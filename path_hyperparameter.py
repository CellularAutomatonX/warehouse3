"""Project hyperparameters.

The original repository stores hyperparameters as class attributes. This file keeps
that public API (`from utils.path_hyperparameter import ph`) while making the
values easier to inspect and override from scripts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class PathHyperparameter:
    # Reproducibility
    random_seed: int = 42

    # Dataset
    dataset_name: str = "LEVIRRRR"
    patch_size: int = 256

    # Training
    epochs: int = 300
    batch_size: int = 4
    inference_ratio: int = 1
    learning_rate: float = 8e-4
    factor: float = 0.8
    patience: int = 12
    warm_up_step: int = 500
    weight_decay: float = 1e-3
    amp: bool = True
    max_norm: float = 20.0

    # Checkpointing / evaluation
    load: str | bool = False
    evaluate_epoch: int = 50
    save_checkpoint: bool = True
    save_interval: int = 10
    save_best_model: bool = True

    # Logging
    log_wandb_project: str = "net1"
    log_path: str = "./log_feature/"

    # Augmentation / model
    noise_p: float = 0.3
    dropout_p: float = 0.1
    y: int = 2
    b: int = 1

    def state_dict(self) -> dict:
        return asdict(self)


# Backwards-compatible global object used by the original code.
ph = PathHyperparameter()

# Backwards-compatible class name.
Path_Hyperparameter = PathHyperparameter
