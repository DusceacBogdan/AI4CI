"""M2, the process twin: the plant one window ahead (Milestone 2, section 4.1). training/m2.py trains it.

One gradient boosting model per sensor and pump. Each sees the window before the predicted one, and the setpoints in
force and safe mode in both. For chlorine, a straight line on the dose gaps comes first. The difference to the observed
values, the residual, shows a mismatch between commands and sensors. Fed with its own predictions, M2 simulates an
action several windows ahead.

A plant window joins the rows of the three PLCs. Arrays have one row per plant window and the columns STATE or
SETTINGS.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from threadpoolctl import threadpool_limits

from common.registers import REGISTERS
from common.schemas import PLC_FOR_STAGE, STAGE_FIELDS
from features.windows import WINDOW

PLCS = tuple(sorted(PLC_FOR_STAGE.values()))
SENSOR_COLUMNS = {f"{plc} {sensor}": (plc, sensor)
                  for stage, plc in PLC_FOR_STAGE.items() for sensor in sorted(STAGE_FIELDS[stage])}
SENSORS = tuple(SENSOR_COLUMNS)  # the mean of the window
PUMPS = tuple(f"{plc} pump_on" for plc in PLCS)  # the last reading of the window
STATE = SENSORS + PUMPS
CHLORINE, PH = "PLC-2 chlorine_mg_l", "PLC-2 ph"
INTAKE_PUMP, DOSING_PUMP = "PLC-1 pump_on", "PLC-2 pump_on"
SETTINGS = (*(f"sp_{r.name}" for r in REGISTERS), "safe_mode_any")  # setpoints in force at the end of the window

# The dose gap is the distance between chlorine and the value that the dose and the flow lead to in the end. It is 0
# while the intake pump is off: with no flow, chlorine does not move.
GAPS = ("dose gap", "dose gap before the change")
INPUTS = (*STATE, *SETTINGS, *(f"change of {name}" for name in SETTINGS), *GAPS)
GAP_COLUMNS = [INPUTS.index(name) for name in GAPS]
DOSING_MODE = ("sp_dosing_pump_mode", "change of sp_dosing_pump_mode")
DOSE = ("sp_dosing_rate_sp", "change of sp_dosing_rate_sp")
# The dose does not move water. So only the models of chlorine and pH see these, and the dosing pump sees its own mode.
# Chlorine sees the dose only through the gaps, or a high dose would move it in still water.
CHEMISTRY = {CHLORINE, PH, *DOSING_MODE, *DOSE, *GAPS}
INPUTS_OF = {
    target: tuple(name for name in INPUTS if name not in CHEMISTRY or target == PH
                  or (target == CHLORINE and name not in DOSE) or (target == DOSING_PUMP and name in DOSING_MODE))
    for target in STATE}
# Predicted as the change from the window before. Pressures and pumps jump, so they are predicted as a value.
AS_CHANGE = tuple(name for name in SENSORS if not name.endswith("pressure_bar"))

# Each of these sensors follows a setpoint directly. The inflow and the intake pressure jump when the pump switches, at
# a moment that no input tells.
ALARM_SENSORS = (CHLORINE, "PLC-3 pressure_bar")
AVERAGED = 4  # windows, in a score


class PlantWindows(NamedTuple):
    """The windows of a table, sorted by run and time."""

    run: np.ndarray
    start: np.ndarray
    state: np.ndarray
    settings: np.ndarray
    rows: np.ndarray  # the row of each of PLCS in the table

    def ahead(self, steps: int) -> np.ndarray:
        """Index of every window whose run also has all of the next windows, up to this many steps."""
        return np.flatnonzero((self.run[steps:] == self.run[:-steps])
                              & (self.start[steps:] - self.start[:-steps] == steps * np.timedelta64(WINDOW)))


def plant_windows(table: pa.Table) -> PlantWindows:
    """Join the rows of the PLCs. They may come in any order. Raises ValueError if a PLC lacks a window."""
    rows = pc.sort_indices(table, [(name, "ascending") for name in ("run_id", "window_start", "plc_id")]).to_numpy()
    run, start, plc = (table[name].to_numpy()[rows] for name in ("run_id", "window_start", "plc_id"))
    n = len(PLCS)
    if len(rows) % n or (plc != np.tile(PLCS, len(rows) // n)).any() or any(
            (column != np.repeat(column[::n], n)).any() for column in (run, start)):
        raise ValueError(f"every window needs one row of each PLC ({', '.join(PLCS)})")
    rows = rows.reshape(-1, n)

    def column(plc: str, name: str) -> np.ndarray:
        return table[name].to_numpy()[rows[:, PLCS.index(plc)]]

    return PlantWindows(
        run[::n], start[::n],
        np.column_stack([*(column(plc, f"{sensor}_mean") for plc, sensor in SENSOR_COLUMNS.values()),
                         *(column(plc, "pump_on_last") for plc in PLCS)]),
        np.column_stack([*(column(r.plc, f"sp_{r.name}") for r in REGISTERS), column(PLCS[0], "safe_mode_any")]), rows)


def flowing(state: np.ndarray) -> np.ndarray:
    return state[:, STATE.index(INTAKE_PUMP)] > 0.5  # a rollout can give a part of a pump


def inputs(state: np.ndarray, before: np.ndarray, now: np.ndarray) -> np.ndarray:
    """The columns INPUTS, from the state and settings of a window and the settings of the next one."""
    def gap(settings: np.ndarray) -> np.ndarray:
        mode, dose, flow = (settings[:, SETTINGS.index(name)]
                            for name in ("sp_dosing_pump_mode", "sp_dosing_rate_sp", "sp_intake_flow_sp"))
        target = mode * (dose / 3.6) / (flow / 10)  # g/h to mg/s, 0.1 L/s to L/s
        return np.where(flowing(state), target - state[:, STATE.index(CHLORINE)], 0)

    return np.column_stack([state, now, now - before, gap(now), gap(before)])


def on_the_line(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The part of the change of chlorine that is linear in the dose gaps. x: the columns INPUTS."""
    return (x[:, GAP_COLUMNS] * weights).sum(axis=1)


def predict(artifact: dict, state: np.ndarray, before: np.ndarray, now: np.ndarray) -> np.ndarray:
    """The state of the next window. before, now: the settings of the given window and of the next one."""
    x, columns = inputs(state, before, now), []
    with threadpool_limits(1, "openmp"):  # for the few rows of one window, threads cost more time than they save
        for target, model in artifact["models"].items():
            y = model.predict(x[:, [INPUTS.index(name) for name in artifact["inputs"][target]]])
            if target == CHLORINE:  # exactly 0 in still water, or small errors of the trees add up in a rollout
                y = np.where(flowing(state), y + on_the_line(x, artifact["gap_weights"]), 0)
            columns.append(y + state[:, STATE.index(target)] if target in artifact["as_change"] else y)
    return np.maximum(np.column_stack(columns), 0)


def rollout(artifact: dict, state: np.ndarray, settings: np.ndarray) -> np.ndarray:
    """The states of the next windows, shape (steps, windows, STATE). Each prediction is the state of the next step.

    settings: shape (steps + 1, windows, SETTINGS), first those of the given window, then those of every step.
    """
    states = []
    for before, now in zip(settings, settings[1:]):
        state = predict(artifact, state, before, now)
        states.append(state)
    return np.stack(states)


def score(artifact: dict, table: pa.Table) -> np.ndarray:
    """One score per row of the table and sensor of SENSORS: the residual, averaged with its sign over the last 4
    windows, without the sign. NaN if the PLC has no such sensor or one of the 4 residuals is missing.
    """
    windows = plant_windows(table)
    before, sensors = windows.ahead(1), len(SENSORS)
    # The first window of a run has no residual. So an average never reaches into another run or over a gap.
    residuals = np.full((AVERAGED - 1 + len(windows.run), sensors), np.nan)
    if len(before):  # a new run has only one window
        residuals[AVERAGED - 1 + before + 1] = (windows.state[before + 1] - predict(
            artifact, windows.state[before], windows.settings[before], windows.settings[before + 1]))[:, :sensors]
    averages = np.abs(np.lib.stride_tricks.sliding_window_view(residuals, AVERAGED, axis=0).mean(axis=-1))
    scores = np.full((table.num_rows, sensors), np.nan)
    for i, (plc, _) in enumerate(SENSOR_COLUMNS.values()):
        scores[windows.rows[:, PLCS.index(plc)], i] = averages[:, i]
    return scores


def flag(scores: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    """One flag per row: a score is at or above the threshold of its sensor. NaN is never flagged."""
    return np.any([scores[:, SENSORS.index(name)] >= threshold for name, threshold in thresholds.items()], axis=0)
