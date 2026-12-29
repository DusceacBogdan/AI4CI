"""M3, the attack classifier: serving-only prediction (Milestone 2, section 4.1). training/m3.py trains it.

Multi-class HistGradientBoostingClassifier on PLC-agnostic window features plus the capped, OOF-normalized M2 residual
of the row's alarm sensor, calibrated with 1-parameter positive temperature scaling. To classify a window, M3 needs the
rows of the last NEEDED windows of all PLCs, or all rows since the start of the run.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pyarrow as pa
from threadpoolctl import threadpool_limits

from common.registers import REGISTERS
from common.schemas import AttackType
from features.windows import WINDOW
from models.m2 import ALARM_SENSORS, PLCS, SENSOR_COLUMNS, SENSORS, SETTINGS, plant_windows

NORMAL = "normal"
CLASSES = (NORMAL, *(kind.value for kind in AttackType))

MODBUS_FEATURES = (
    "reads", "writes", "exceptions", "registers", "new_source_registers", "write_gap_min_s", "unplanned_writes",
)
CONTEXT_FEATURES = ("in_maintenance", "safe_mode", "safe_mode_any")
DERIVED_FEATURES = ("sp_out_of_range", "sensor_out_of_reach", "windows_since_change", "m2_alarm_norm")
FEATURES = (*MODBUS_FEATURES, *CONTEXT_FEATURES, *DERIVED_FEATURES)

M2_CAP = 12.0
LONGEST = 40  # windows since a setpoint change, also if there was none
NEEDED = LONGEST + 1  # windows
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


def reach(operator_ranges: dict[str, tuple[int, int]]) -> dict[str, tuple[float, float]]:
    """Alarm sensor -> lowest and highest value that setpoints from the operator range lead to.

    Chlorine: dose / flow, as in models/m2.py. Pressure: the setpoint.
    """
    (dose_low, dose_high), (flow_low, flow_high), (pressure_low, pressure_high) = (
        operator_ranges[name] for name in ("dosing_rate_sp", "intake_flow_sp", "pressure_sp"))
    return dict(zip(ALARM_SENSORS, (
        (dose_low / 3.6 / (flow_high / 10), dose_high / 3.6 / (flow_low / 10)),  # g/h to mg/s, 0.1 L/s to L/s
        (pressure_low / 100, pressure_high / 100))))  # 0.01 bar to bar


def since_change(table: pa.Table) -> np.ndarray:
    """Per row: windows since a setpoint in force of this PLC last changed within the run, at most LONGEST."""
    windows, since = plant_windows(table), np.empty(table.num_rows)
    index, new_run = np.arange(len(windows.run)), np.append(True, windows.run[1:] != windows.run[:-1])
    first = np.maximum.accumulate(np.where(new_run, index, 0))  # the first window of the same run
    for i, plc in enumerate(PLCS):
        mine = windows.settings[:, [SETTINGS.index(f"sp_{r.name}") for r in REGISTERS if r.plc == plc]]
        changed = np.append(False, (mine[1:] != mine[:-1]).any(axis=1))
        last = np.maximum.accumulate(np.where(changed, index, 0))
        passed = (windows.start - windows.start[last]) / np.timedelta64(WINDOW)
        # A change in the first window of a run is only the border between two runs.
        since[windows.rows[:, i]] = np.where(last > first, np.minimum(passed, LONGEST), LONGEST)
    return since


def derived_features(
    table: pa.Table,
    m2_scores: Optional[np.ndarray],
    m2_scales: Optional[dict[str, float]],
    operator_ranges: Optional[dict[str, tuple[int, int]]] = None,
    m2_cap: float = M2_CAP,
) -> dict[str, np.ndarray]:
    """PLC-agnostic features computed from window columns and caller-supplied M2 scores."""
    plc = _col(table, "plc_id")
    n = len(plc)
    ranges = default_operator_ranges() if operator_ranges is None else operator_ranges

    sp_out = np.zeros(n, dtype=float)
    for reg_name, (low, high) in ranges.items():
        value = _col(table, f"sp_{reg_name}").astype(float)  # NaN in the rows of the other PLCs
        sp_out = np.maximum(sp_out, ((value < low) | (value > high)).astype(float))

    out_of_reach = np.zeros(n, dtype=float)
    m2_norm = np.full(n, np.nan, dtype=float)
    for sensor, (low, high) in reach(ranges).items():
        sensor_plc, name = SENSOR_COLUMNS[sensor]
        mask = plc == sensor_plc
        value = _col(table, f"{name}_mean").astype(float)[mask]
        out_of_reach[mask] = np.fmax(np.maximum(low - value, value - high) / (high - low), 0)  # 0 without a reading
        if m2_scores is not None and m2_scales:
            if m2_scales[sensor] <= 0:
                raise ValueError(f"m2_scales[{sensor!r}] must be positive")
            m2_norm[mask] = np.minimum(m2_scores[mask, SENSORS.index(sensor)] / m2_scales[sensor], m2_cap)

    return {
        # Every flood of train has function code 6, and M3 would learn the code.
        "writes": (_col(table, "writes_single") + _col(table, "writes_multiple")).astype(float),
        "sp_out_of_range": sp_out,
        "sensor_out_of_reach": out_of_reach,
        "windows_since_change": since_change(table),
        "m2_alarm_norm": m2_norm,
    }


def matrix(
    table: pa.Table,
    features: Iterable[str],
    m2_scores: Optional[np.ndarray] = None,
    m2_scales: Optional[dict[str, float]] = None,
    operator_ranges: Optional[dict[str, tuple[int, int]]] = None,
    m2_cap: float = M2_CAP,
) -> np.ndarray:
    """Float64 feature matrix matching features order. Raises ValueError if required M2 inputs are missing."""
    feature_list = tuple(features)
    if "m2_alarm_norm" in feature_list and (m2_scores is None or not m2_scales):
        raise ValueError("m2_scores and m2_scales are required when 'm2_alarm_norm' is in features")
    if {"sp_out_of_range", "sensor_out_of_reach"} & set(feature_list) and operator_ranges is None:
        raise ValueError("operator_ranges is required for 'sp_out_of_range' and 'sensor_out_of_reach'")

    derived = derived_features(table, m2_scores, m2_scales, operator_ranges, m2_cap)
    columns = [derived[name] if name in derived else _col(table, name).astype(float) for name in feature_list]
    return np.column_stack(columns)


def predict_proba(
    artifact: dict,
    table: pa.Table,
    m2_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predicted class probabilities of shape (N, len(artifact['classes'])), aligned to artifact['classes'].

    table: the rows of the last NEEDED windows of all PLCs, or all rows since the start of the run. With fewer rows,
    windows_since_change can be wrong.
    """
    x = matrix(
        table,
        artifact["features"],
        m2_scores=m2_scores,
        m2_scales=artifact.get("m2_scales"),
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
