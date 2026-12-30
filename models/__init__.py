"""Model server for M1, M2 and M3."""

from __future__ import annotations

from pathlib import Path

import joblib
import pyarrow as pa
import sklearn

from common.reference import Reference
from features.windows import EPOCH, FEATURE_VERSION, FeatureBuilder

# PLC -> the features of a window without any event. Those that are None here can be missing.
EMPTY = {row.plc_id: row.features for row in FeatureBuilder(Reference(assets=[])).window(EPOCH, ())}
SCHEMA = pa.schema([  # of the tables that the models get
    ("run_id", pa.string()), ("window_start", pa.timestamp("us", tz="UTC")), ("plc_id", pa.string()),
    *((name, pa.float64()) for name in dict.fromkeys(name for features in EMPTY.values() for name in features)),
])


def load(path: Path) -> dict:
    """Read the file of a trained model. Raises ValueError if it is damaged, or if it needs other features than this
    code computes or another scikit-learn.
    """
    try:
        # This runs code from the file. Load only files from our own model registry.
        artifact = joblib.load(path)
        needed, trained_with = artifact["feature_version"], artifact.get("sklearn_version", sklearn.__version__)
    except Exception as exc:  # a damaged file can raise anything
        raise ValueError(f"{Path(path).name} cannot be read as a model ({type(exc).__name__})") from exc
    if needed != FEATURE_VERSION:
        raise ValueError(f"the model needs feature version {needed}, this code has {FEATURE_VERSION}")
    if trained_with != sklearn.__version__:  # it would load with a warning, and could give other scores
        raise ValueError(f"the model needs scikit-learn {trained_with}, installed is {sklearn.__version__}")
    return artifact
