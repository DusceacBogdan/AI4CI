"""Prediction errors of M2, next to persistence and next to the physics of the plant (Milestone 2, section 6.3)."""

from __future__ import annotations

from statistics import fmean
from typing import Callable, Iterable

import numpy as np

from common.registers import BY_NAME, REGISTERS
from common.schemas import PLC_FOR_STAGE
from etl.snapshots import Snapshot, attack_free
from etl.splits import CONFIG
from features.windows import WINDOW
from models.m2 import CHLORINE, PLCS, SENSOR_COLUMNS, STATE, plant_windows, rollout
from simulator.config import load_config
from simulator.plant import Plant
from simulator.run import TELEMETRY_INTERVAL_S

OUTFLOW = "PLC-3 outflow_lps"
DOSES = (0, 25, 55, 75, 100, 126, 150, 175, 196, 200)  # g/h
DEFAULT_DOSE, HIGH_DOSE = BY_NAME["dosing_rate_sp"].default, 200
AFTER = (2, 10)  # windows
LEVEL_M = 3.2


def errors(artifact: dict, snapshot: Snapshot, horizons: Iterable[int]) -> list[dict]:
    """Mean absolute error of M2 and of persistence per sensor, for each number of windows ahead.

    Over the pairs of evaluation.baselines.persistence(): both windows are attack-free at the PLC and have readings.
    The rollout gets the recorded setpoints and safe mode of the windows ahead. Persistence does not use them.
    """
    windows = plant_windows(snapshot.table)
    free = attack_free(snapshot)[windows.rows]
    results = [{"plc_id": plc, "sensor": sensor, "m2": {}, "persistence": {}}
               for plc, sensor in SENSOR_COLUMNS.values()]
    for h in horizons:
        start = windows.ahead(h)
        predicted = rollout(artifact, windows.state[start], np.stack([windows.settings[start + k]
                                                                      for k in range(h + 1)]))[-1]
        for i, result in enumerate(results):
            plc, truth, current = PLCS.index(result["plc_id"]), windows.state[start + h, i], windows.state[start, i]
            pair = free[start, plc] & free[start + h, plc] & ~np.isnan(truth - current)
            result["m2"][h] = float(np.abs(truth - predicted[:, i])[pair].mean())
            result["persistence"][h] = float(np.abs(truth - current)[pair].mean())
    return results


def physics(dose: int, change: Callable[[Plant], None], steps: int, intake_on: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The states and settings of steps + 1 plant windows, without noise and with a constant demand.

    In the first window the plant is settled at this dose. change(plant) happens at the start of the second one.
    """
    parameters = load_config(CONFIG).plant
    plant = Plant(parameters.model_copy(update={"initial_level_m": LEVEL_M}))
    plant.intake_on = intake_on  # it stays so, because the level is between the start and the stop level
    plant.setpoints["dosing_rate_sp"] = dose
    plant.chlorine = dose / 3.6 / (plant.setpoints["intake_flow_sp"] / 10)
    states, settings = [], []
    for step in range(steps + 1):
        if step == 1:
            change(plant)
        readings = []
        for second in range(int(WINDOW.total_seconds())):
            plant.update(parameters.demand_base_lps)
            if second % TELEMETRY_INTERVAL_S == 0:
                readings.append({PLC_FOR_STAGE[stage]: reading for stage, reading in plant.readings().items()})
            plant.advance(1.0)
        states.append([*(fmean(r[plc][1][sensor] for r in readings) for plc, sensor in SENSOR_COLUMNS.values()),
                       *(float(readings[-1][plc][0]) for plc in PLCS)])
        settings.append([*(plant.setpoints[r.name] for r in REGISTERS), float(bool(plant.safe_mode))])
    return np.array(states), np.array(settings)


def against_physics(artifact: dict) -> dict:
    """{"doses": {dose: result}, "doses_intake_stopped": the same, "safe_mode": {PLC: result}}, result: sensor ->
    windows ahead -> plant and M2.

    The dose changes from its default. Safe mode starts after a dose of 200 g/h.
    """
    def compare(dose: int, change: Callable[[Plant], None], *sensors: str, intake_on: bool = True) -> dict:
        states, settings = physics(dose, change, max(AFTER), intake_on)
        predicted = rollout(artifact, states[:1], settings[:, np.newaxis])[:, 0]
        return {sensor: {h: {"plant": float(states[h, STATE.index(sensor)]),
                             "m2": float(predicted[h - 1, STATE.index(sensor)])} for h in AFTER} for sensor in sensors}

    def doses(intake_on: bool) -> dict:
        return {dose: compare(DEFAULT_DOSE, lambda plant: plant.setpoints.update(dosing_rate_sp=dose), CHLORINE,
                              intake_on=intake_on) for dose in DOSES}

    return {
        "doses": doses(True), "doses_intake_stopped": doses(False),
        "safe_mode": {plc: compare(HIGH_DOSE, lambda plant: plant.enter_safe_mode(plc), CHLORINE, OUTFLOW)
                      for plc in PLCS}}
