"""Locate the repository, the configuration files and DATA_ROOT."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"


def data_root() -> Path:
    """DATA_ROOT from the GASFLUX_DATA_ROOT variable or config/paths.local.yaml."""
    env = os.environ.get("GASFLUX_DATA_ROOT")
    if env:
        return Path(env)
    local = CONFIG_DIR / "paths.local.yaml"
    if local.exists():
        return Path(yaml.safe_load(local.read_text(encoding="utf-8"))["DATA_ROOT"])
    raise FileNotFoundError("set GASFLUX_DATA_ROOT or create config/paths.local.yaml")


def load_stations() -> dict:
    return yaml.safe_load((CONFIG_DIR / "stations.yaml").read_text(encoding="utf-8"))


def analysis_stations() -> list[str]:
    """Stations that enter the results (entries without ``exclude: true``)."""
    return [name for name, cfg in load_stations()["stations"].items() if not cfg.get("exclude")]
