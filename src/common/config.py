# Shared configuration loading for client and server.
"""Configuration loading for the federated learning task.

Reads YAML config files into plain mappings shared by the server and
the clients, so every participant runs from the same settings.
Configs are plain mappings, so server and clients read the same settings.
YAML files are read into plain mappings for both sides.
Empty YAML files return an empty dictionary.
"""
from pathlib import Path
from typing import Any

import yaml


Config = dict[str, Any]


def load_config(config_path: str | Path) -> Config:
    """Load a YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")

    return config
