import os
import json
import random
from datetime import datetime
from typing import Dict, Any

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # More deterministic behavior.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_json(path: str) -> Dict[str, Any]:
    """
    Load JSON config file.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Dict[str, Any], path: str) -> None:
    """
    Save dictionary as JSON.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def ensure_dir(path: str) -> None:
    """
    Create directory if it does not exist.
    """
    if path:
        os.makedirs(path, exist_ok=True)


def get_device() -> torch.device:
    """
    Return cuda if available, otherwise cpu.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_run_dir(base_dir: str, dataset_name: str) -> str:
    """
    Create a unique run directory for one experiment.
    Example:
        results/logs/mooc_20260526_153200
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, f"{dataset_name}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count trainable parameters.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    """
    Move all tensors in a batch dictionary to device.
    """
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_metric: float,
    path: str,
    extra: Dict[str, Any] = None,
) -> None:
    """
    Save model checkpoint.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_metric": best_metric,
    }

    if extra is not None:
        checkpoint.update(extra)

    torch.save(checkpoint, path)


def load_checkpoint(
    model: torch.nn.Module,
    path: str,
    optimizer: torch.optim.Optimizer = None,
    device: torch.device = None,
) -> Dict[str, Any]:
    """
    Load model checkpoint.
    """
    if device is None:
        device = get_device()

    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint


def print_config(config: Dict[str, Any]) -> None:
    """
    Pretty print config.
    """
    print(json.dumps(config, indent=2))


def merge_config_with_args(config: Dict[str, Any], args_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Override config values with command-line args when args are not None.
    """
    merged = dict(config)

    for key, value in args_dict.items():
        if value is not None:
            merged[key] = value

    return merged