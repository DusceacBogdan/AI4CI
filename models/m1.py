"""M1, the network anomaly detector: serving-only scoring (Milestone 2, section 4.1). training/m1.py trains it."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pyarrow as pa

# Left out: unknown_source_commands is always 0 in training, and a tree never splits on a constant.
# in_maintenance is rare, so with it planned maintenance looks unusual.
FEATURES = ("reads", "writes_single", "writes_multiple", "exceptions", "sources", "registers", "new_source_registers",
            "write_gap_min_s", "unplanned_writes")


def matrix(rows: pa.Table, features: Iterable[str]) -> np.ndarray:
    return np.column_stack([rows[name].to_numpy() for name in features])


def score(artifact: dict, rows: pa.Table) -> np.ndarray:
    """One score per row, higher is more unusual. A window is flagged from artifact["threshold"] on."""
    return -artifact["model"].score_samples(matrix(rows, artifact["features"]))
