"""M3, the attack classifier: serving-only prediction (Milestone 2, section 4.1). training/m3.py trains it.

Multi-class HistGradientBoostingClassifier on PLC-agnostic window features plus the capped, OOF-normalized M2 residual
of the row's alarm sensor. Outputs class probabilities in CLASSES order for the Decision Maker.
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


def _softmax(logits: np.ndarray) -> np.ndarray:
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
    m2_cap: float = M2_CAP,
) -> dict[str, np.ndarray]:
    """PLC-agnostic summary features computed from window columns and caller-supplied M2 scores."""
    plc = _col(table, "plc_id")
    n = len(plc)

    sp_out = np.zeros(n, dtype=float)
    for register in REGISTERS:
        if register.operator_range and f"sp_{register.name}" in table.column_names:
            low, high = register.operator_range
            value = _col(table, f"sp_{register.name}").astype(float)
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
            sensor_plc, _ = SENSOR_COLUMNS[sensor]
            idx = SENSORS.index(sensor)
            mask = plc == sensor_plc
            if mask.any():
                raw = m2_scores[mask, idx] / m2_scales[sensor]
                m2_norm[mask] = np.where(np.isnan(raw), np.nan, np.minimum(raw, m2_cap))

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
    m2_cap: float = M2_CAP,
    m1_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Float64 feature matrix matching features order. Preserves NaN for missing sensors and M2 scores."""
    feature_list = tuple(features)
    derived = derived_features(table, m2_scores, m2_scales, safe_bands, m2_cap)
    columns = []
    for name in feature_list:
        if name == "m1_score":
            if m1_scores is None:
                raise ValueError("m1_scores must be provided when 'm1_score' is in features")
            columns.append(np.asarray(m1_scores, dtype=float))
        elif name in derived:
            columns.append(derived[name])
        else:
            columns.append(_col(table, name).astype(float))
    return np.column_stack(columns)


def predict_proba(
    artifact: dict,
    table: pa.Table,
    m2_scores: Optional[np.ndarray] = None,
    m1_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predicted class probabilities of shape (N, len(CLASSES)), aligned to artifact['classes']."""
    x = matrix(
        table,
        artifact["features"],
        m2_scores=m2_scores,
        m2_scales=artifact.get("m2_scales"),
        safe_bands=artifact.get("safe_bands"),
        m2_cap=artifact.get("m2_cap", M2_CAP),
        m1_scores=m1_scores,
    )
    with threadpool_limits(1, "openmp"):
        probs = artifact["model"].predict_proba(x)
        temperature = artifact.get("temperature")
        if temperature is not None:
            probs = _softmax(np.log(np.clip(probs, PROB_CLIP, 1.0)) / float(temperature))
    return probs


def predict(
    artifact: dict,
    table: pa.Table,
    m2_scores: Optional[np.ndarray] = None,
    m1_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predicted class label for each row."""
    classes = np.asarray(artifact["classes"])
    return classes[predict_proba(artifact, table, m2_scores=m2_scores, m1_scores=m1_scores).argmax(axis=1)]
