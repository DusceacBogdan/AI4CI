"""M3, the attack classifier: serving-only prediction (Milestone 2, section 4.1). training/m3.py trains it.

Multi-class HistGradientBoostingClassifier on PLC-agnostic window features plus the capped, OOF-normalized M2 residual
of the row's alarm sensor, calibrated with 1-parameter positive temperature scaling.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pyarrow as pa
from threadpoolctl import threadpool_limits

from common.registers import REGISTERS
from common.schemas import PLC_FOR_STAGE, AttackType
from models.m2 import ALARM_SENSORS, SENSOR_COLUMNS, SENSORS

NORMAL = "normal"
CLASSES = (NORMAL, *(kind.value for kind in AttackType))

MODBUS_FEATURES = (
    "reads", "writes_single", "writes_multiple", "exceptions",
    "registers", "new_source_registers", "write_gap_min_s", "unplanned_writes",
)
CONTEXT_FEATURES = ("in_maintenance", "safe_mode", "safe_mode_any")
DERIVED_FEATURES = ("sp_out_of_range", "sensor_out_of_band", "m2_alarm_norm")
FEATURES = (*MODBUS_FEATURES, *CONTEXT_FEATURES, *DERIVED_FEATURES)

M2_CAP = 12.0
PROB_CLIP = 1e-6


def default_operator_ranges() -> dict[str, tuple[int, int]]:
    """Current operator ranges from common.registers, frozen into each trained artifact."""
    return {r.name: r.operator_range for r in REGISTERS if r.operator_range is not None}


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _col(table: pa.Table, name: str) -> np.ndarray:
    return table[name].to_numpy(zero_copy_only=False)


def derived_features(
    table: pa.Table,
    m2_scores: Optional[np.ndarray],
    m2_scales: Optional[dict[str, float]],
    safe_bands: Optional[dict[str, dict[str, tuple[float, float]]]],
    operator_ranges: Optional[dict[str, tuple[int, int]]] = None,
    m2_cap: float = M2_CAP,
) -> dict[str, np.ndarray]:
    """PLC-agnostic summary features computed from window columns and caller-supplied M2 scores.

    Duplicates the setpoint and safe-band checks of evaluation/baselines.py so models/ stays isolated from evaluation/.
    """
    plc = _col(table, "plc_id")
    n = len(plc)
    ranges = default_operator_ranges() if operator_ranges is None else operator_ranges

    sp_out = np.zeros(n, dtype=float)
    for reg_name, (low, high) in ranges.items():
        col_name = f"sp_{reg_name}"
        if col_name in table.column_names:
            value = _col(table, col_name).astype(float)
            sp_out = np.maximum(sp_out, ((value < low) | (value > high)).astype(float))

    band_out = np.zeros(n, dtype=float)
    if safe_bands:
        for stage, bands in safe_bands.items():
            stage_plc = PLC_FOR_STAGE[stage]
            for name, (low, high) in bands.items():
                col_name = f"{name}_last"
                if col_name in table.column_names:
                    value = _col(table, col_name).astype(float)
                    band_out = np.maximum(band_out, ((plc == stage_plc) & ((value < low) | (value > high))).astype(float))

    m2_norm = np.full(n, np.nan, dtype=float)
    if m2_scores is not None and m2_scales:
        for sensor in ALARM_SENSORS:
            if m2_scales[sensor] <= 0:
                raise ValueError(f"m2_scales[{sensor!r}] must be positive")
            sensor_plc, _ = SENSOR_COLUMNS[sensor]
            idx = SENSORS.index(sensor)
            mask = plc == sensor_plc
            if mask.any():
                raw = m2_scores[mask, idx] / m2_scales[sensor]
                m2_norm[mask] = np.minimum(raw, m2_cap)

    return {
        "sp_out_of_range": sp_out,
        "sensor_out_of_band": band_out,
        "m2_alarm_norm": m2_norm,
    }


def matrix(
    table: pa.Table,
    features: Iterable[str],
    m2_scores: Optional[np.ndarray] = None,
    m2_scales: Optional[dict[str, float]] = None,
    safe_bands: Optional[dict[str, dict[str, tuple[float, float]]]] = None,
    operator_ranges: Optional[dict[str, tuple[int, int]]] = None,
    m2_cap: float = M2_CAP,
) -> np.ndarray:
    """Float64 feature matrix matching features order. Raises ValueError if required M2 inputs are missing."""
    feature_list = tuple(features)
    if "m2_alarm_norm" in feature_list and (m2_scores is None or not m2_scales):
        raise ValueError("m2_scores and m2_scales are required when 'm2_alarm_norm' is in features")
    if "sensor_out_of_band" in feature_list and not safe_bands:
        raise ValueError("safe_bands is required when 'sensor_out_of_band' is in features")
    if "sp_out_of_range" in feature_list and operator_ranges is None:
        raise ValueError("operator_ranges is required when 'sp_out_of_range' is in features")

    derived = derived_features(table, m2_scores, m2_scales, safe_bands, operator_ranges, m2_cap)
    columns = [derived[name] if name in derived else _col(table, name).astype(float) for name in feature_list]
    return np.column_stack(columns)


def predict_proba(
    artifact: dict,
    table: pa.Table,
    m2_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predicted class probabilities of shape (N, len(artifact['classes'])), aligned to artifact['classes']."""
    x = matrix(
        table,
        artifact["features"],
        m2_scores=m2_scores,
        m2_scales=artifact.get("m2_scales"),
        safe_bands=artifact.get("safe_bands"),
        operator_ranges=artifact.get("operator_ranges"),
        m2_cap=artifact.get("m2_cap", M2_CAP),
    )
    classes = artifact["classes"]
    temperature = artifact.get("temperature")
    if temperature is not None and float(temperature) <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    with threadpool_limits(1, "openmp"):
        raw = artifact["model"].predict_proba(x)
        probs = np.zeros((len(x), len(classes)), dtype=float)
        present = np.zeros(len(classes), dtype=bool)
        for col_i, cls_idx in enumerate(artifact["model"].classes_):
            probs[:, int(cls_idx)] = raw[:, col_i]
            present[int(cls_idx)] = True
        if temperature is not None:
            logits = np.full_like(probs, -np.inf)
            logits[:, present] = np.log(np.clip(probs[:, present], PROB_CLIP, 1.0)) / float(temperature)
            probs = softmax(logits)
    return probs


def predict(
    artifact: dict,
    table: pa.Table,
    m2_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predicted class label for each row."""
    classes = np.asarray(artifact["classes"])
    return classes[predict_proba(artifact, table, m2_scores=m2_scores).argmax(axis=1)]
