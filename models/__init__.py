"""Model server for M1, M2 and M3."""

from __future__ import annotations

from pathlib import Path

import joblib

from features.windows import FEATURE_VERSION


def load(path: Path) -> dict:
    """Read the file of a trained model. Raises ValueError if it is damaged or needs other features than this code
    computes.
    """
    try:
        # This runs code from the file. Load only files from our own model registry.
        artifact = joblib.load(path)
        needed = artifact["feature_version"]
    except Exception as exc:  # a damaged file can raise anything
        raise ValueError(f"{Path(path).name} cannot be read as a model ({type(exc).__name__})") from exc
    if needed != FEATURE_VERSION:
        raise ValueError(f"the model needs feature version {needed}, this code has {FEATURE_VERSION}")
    return artifact
