"""Deterministic seeding, device selection, and YAML config helpers."""

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(device_pref: str = "auto") -> torch.device:
    """Resolve device preference ('auto', 'cuda', 'cpu', etc.)."""
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file into a nested dictionary."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
