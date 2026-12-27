"""Model server for M1, M2 and M3."""

from __future__ import annotations

from pathlib import Path

import joblib

from features.windows import FEATURE_VERSION


def load(path: Path) -> dict:
    """Read the file of a trained model. Raises ValueError if it needs other features than this code computes."""
    # This runs code from the file. Load only files from our own model registry.
    artifact = joblib.load(path)
    if artifact["feature_version"] != FEATURE_VERSION:
        raise ValueError(f"the model needs feature version {artifact['feature_version']}, "
                         f"this code has {FEATURE_VERSION}")
    return artifact
