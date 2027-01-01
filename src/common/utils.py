# Small shared utilities for training and evaluation.
"""Seed helpers shared by the federated-learning client and server.
Seeds are set for Python, NumPy, and PyTorch together.
CUDA seeds are set on all GPUs when CUDA is available.
A shared seed keeps client and server runs reproducible.
The set_seed function accepts a single integer seed for all supported random number generators."""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible local experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
