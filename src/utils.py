"""Shared utilities: config loading, logging, reproducibility, artifact I/O."""
from __future__ import annotations

import json
import logging
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml


def load_yaml(path: str | Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str, log_dir: str | Path | None = None, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:  # avoid duplicate handlers on repeated calls
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_handler = logging.FileHandler(Path(log_dir) / f"run_{ts}.log")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_artifact_bundle(
    output_dir: str | Path,
    model: Any,
    scaler: Any,
    metadata: dict,
    tag: str = "best_model",
) -> Path:
    """Persist model + scaler + metadata together so inference never gets out of sync
    with the exact preprocessing/threshold used at training time."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = timestamp()
    bundle_path = output_dir / f"{tag}_{ts}.joblib"

    joblib.dump({"model": model, "scaler": scaler, "metadata": metadata}, bundle_path)

    # also keep a stable "latest" pointer for easy inference/deployment
    latest_path = output_dir / f"{tag}_latest.joblib"
    joblib.dump({"model": model, "scaler": scaler, "metadata": metadata}, latest_path)

    with open(output_dir / f"{tag}_{ts}_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    return bundle_path


def load_artifact_bundle(path: str | Path) -> dict:
    return joblib.load(path)
