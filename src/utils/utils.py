"""
Utility functions
"""

import json
import random
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer

from ..models.iresnet import (
    IResNet,
    iresnet18,
    iresnet34,
    iresnet50,
    iresnet100,
    iresnet200,
)


def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device_name: str = "cuda") -> torch.device:
    """Get torch device"""
    if device_name == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
        print(
            f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )
    else:
        device = torch.device("cpu")
        print(f"Using device: {device}")
    return device


def count_parameters(model: torch.nn.Module) -> dict:
    """Count model parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total": total_params,
        "trainable": trainable_params,
    }


def format_time(seconds: float) -> str:
    """Format seconds to human-readable time"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def save_training_history(history: dict, save_path: str):
    """Save training history to file"""
    try:
        with open(save_path, "w") as f:
            json.dump(history, f, indent=2)
        print(f"✓ Training history saved to {save_path}")
    except Exception as e:
        print(f"✗ Failed to save training history: {e}")


def load_training_history(load_path: str) -> dict:
    """Load training history from file"""
    try:
        with open(load_path, "r") as f:
            history = json.load(f)
        print(f"✓ Training history loaded from {load_path}")
        return history
    except Exception as e:
        print(f"✗ Failed to load training history: {e}")
        return {}


def load_model(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    device: Optional[torch.device] = None,
):
    if device is None:
        device = torch.device("cpu")

    ckpt = torch.load(checkpoint_path, map_location=device)

    if "model_state_dict" not in ckpt:
        raise KeyError("Checkpoint missing 'model_state_dict'.")

    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    print(f"✓ Model loaded strictly from: {checkpoint_path}")

    if optimizer is not None:
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            print("✓ Optimizer state restored.")
        else:
            print("⚠ No optimizer_state_dict found in checkpoint.")

    if "epoch" in ckpt:
        print(f"  → Epoch: {ckpt['epoch']}")
    if "val_acc" in ckpt:
        print(f"  → Val Acc: {ckpt['val_acc']:.2f}")

    return ckpt


def save_checkpoint(
    model: nn.Module, optimizer: Optimizer, epoch: int, val_acc: float, save_path: str
):
    """Save model checkpoint"""
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
        },
        save_path,
    )
    print(f"✓ Checkpoint saved to {save_path}")


def build_backbone(
    name: str, embedding_size: int = 512, dropout: float = 0.0, fp16: bool = False
) -> IResNet:
    """Build iResNet backbone"""
    backbone_registry = {
        "iresnet18": iresnet18,
        "iresnet34": iresnet34,
        "iresnet50": iresnet50,
        "iresnet100": iresnet100,
        "iresnet200": iresnet200,
    }

    if name not in backbone_registry:
        raise ValueError(
            f"Unknown backbone: {name}. Available: {list(backbone_registry.keys())}"
        )

    return backbone_registry[name](
        num_features=embedding_size, dropout=dropout, fp16=fp16
    )
