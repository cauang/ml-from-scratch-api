"""Persistence of the trained models, with detection of outdated files."""

import hashlib
import logging
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.ml.preprocessing import DatasetEncoder

logger = logging.getLogger(__name__)

_CODE_DIR = Path(__file__).resolve().parent


@dataclass
class ModelBundle:
    credit_encoder: DatasetEncoder
    credit_labels: list[Any]  # "good" / "bad", indexed by class
    credit_models: dict[str, Any]
    wine_encoder: DatasetEncoder
    wine_models: dict[str, Any]


def training_fingerprint(data_dir: Path, mlp_epochs: int) -> str:
    """Hash everything that determines the trained models: code, data, NumPy and epochs."""
    digest = hashlib.sha256(f"numpy={np.__version__};mlp_epochs={mlp_epochs}".encode())
    for path in [*sorted(_CODE_DIR.glob("*.py")), *sorted(data_dir.glob("*.arff"))]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save_bundle(bundle: ModelBundle, path: Path, fingerprint: str) -> None:
    """Write atomically, so a concurrent reader never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(temporary, "wb") as fh:
        pickle.dump({"fingerprint": fingerprint, "bundle": bundle}, fh)
    temporary.replace(path)


def load_bundle(path: Path, fingerprint: str) -> ModelBundle | None:
    """Return the stored bundle, or ``None`` if it is missing, unreadable or outdated.

    Pickle executes code while loading, so ``path`` must only ever point to a file
    produced by this project.
    """
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
    except Exception as exc:  # a stale pickle can fail in many ways (renamed class, truncation...)
        logger.warning("Ignoring unreadable model bundle %s: %r", path, exc)
        return None
    if not isinstance(payload, dict) or payload.get("fingerprint") != fingerprint:
        logger.warning("Ignoring outdated model bundle %s", path)
        return None
    bundle: ModelBundle = payload["bundle"]
    return bundle
