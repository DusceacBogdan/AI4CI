"""Tests for M2. Most use a stub in place of the fitted models, so every expected value is worked out by hand."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from math import exp, inf
from statistics import fmean

import joblib
import numpy as np
import pyarrow as pa
import pytest

import training.m1 as m1
import training.m2 as m2
from common.reference import load_reference
from common.registers import REGISTERS
from common.schemas import PLC_FOR_STAGE, STAGE_FIELDS
from etl.snapshots import Snapshot, attack_free, make_table, write_snapshot
from etl.sweep import run_sweep
from evaluation import baselines
from evaluation.m2 import OUTFLOW, against_physics, errors, physics
from features.windows import FEATURE_VERSION, WINDOW, build_rows
from models import load
from models.m2 import (
    AS_CHANGE, CHEMISTRY, CHLORINE, DOSE, INPUTS, INTAKE_PUMP, PH, SENSORS, SETTINGS, STATE, flag, inputs,
    plant_windows, predict, rollout, score,
)
from simulator.run import simulate
from tests.test_attacks import FOUR, ROOT, attack
from tests.test_etl import record
from tests.test_evaluation import PLCS, flags, snapshot
from tests.test_simulator import CONFIG, config

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning:mlflow")
PRESSURE, LEVEL = "PLC-3 pressure_bar", "PLC-3 tank_level_m"


def steady(windows=20, runs=("run",), attacks=(), **changes) -> Snapshot:
    """A plant in which every sensor reads 1 and every setpoint is the default. changes: as for snapshot()."""
    every = range(windows)
    values = {"safe_mode_any": {(plc, i): 0.0 for plc in PLCS for i in every},
              "pump_on_last": {(plc, i): 1.0 for plc in PLCS for i in every}}
    for stage, plc in PLC_FOR_STAGE.items():
        for sensor in STAGE_FIELDS[stage]:
            values.setdefault(f"{sensor}_mean", {}).update({(plc, i): 1.0 for i in every})
    for r in REGISTERS:
        values[f"sp_{r.name}"] = {(r.plc, i): float(r.default) for i in every}
    for name, change in changes.items():
        values[name].update(change)
    return snapshot(attacks, windows, runs, **values)


class Stub:
    def __init__(self, function):
        self.predict = function


def twin(predictions=()) -> dict:
    """An M2 that predicts no change of a sensor and 0 for pressures and pumps, but for these targets a function of
    the inputs: name -> column."""
    def model(target):
        function = dict(predictions).get(target, lambda x: np.zeros(len(x["PLC-1 pump_on"])))
        return Stub(lambda x: function(dict(zip(INPUTS, x.T))))

    return {"models": {target: model(target) for target in STATE}, "inputs": dict.fromkeys(STATE, INPUTS),
            "as_change": AS_CHANGE, "gap_weights": np.zeros(2)}


# Plant windows and inputs

def test_a_plant_window_joins_the_rows_of_the_three_plcs():
    snap = steady(3, runs=("a", "b"), chlorine_mg_l_mean={("PLC-2", 1): 0.4}, pressure_bar_mean={("PLC-3", 1): 2.1},
                  pump_on_last={("PLC-2", 1): 0.0}, sp_pressure_sp={("PLC-3", 1): 222},
                  safe_mode_any={(plc, 1): 1.0 for plc in PLCS})
    windows = plant_windows(snap.table)
    assert windows.state.shape == (6, 11) and windows.settings.shape == (6, 9) and len(windows.run) == 6
    second = dict(zip(STATE + SETTINGS, [*windows.state[1], *windows.settings[1]]))
    different = {name: value for name, value in second.items() if value != 1.0 and not name.startswith("sp_")}
    assert different == {CHLORINE: 0.4, PRESSURE: 2.1, "PLC-2 pump_on": 0.0} and second["safe_mode_any"] == 1
    assert {n: v for n, v in second.items() if n.startswith("sp_")} == {
        **{f"sp_{r.name}": r.default for r in REGISTERS}, "sp_pressure_sp": 222}
    assert windows.ahead(1).tolist() == [0, 1, 3, 4] and windows.ahead(2).tolist() == [0, 3]
    assert windows.ahead(3).tolist() == windows.ahead(9).tolist() == []

    order = np.random.default_rng(1).permutation(18)  # the rows may come in any order
    mixed = plant_windows(snap.table.take(order))
    assert (mixed.state == windows.state).all() and (order[mixed.rows] == windows.rows).all()


def test_a_missing_or_repeated_row_is_an_error():
    table = steady(5).table
    twice = [0, *range(5), *range(6, 15)]  # window 0 has PLC-1 twice and no PLC-2
    for rows in ([*range(7), *range(8, 15)], [*range(12)], [*range(15), 3], [0], twice):
        with pytest.raises(ValueError, match="one row of each PLC"):
            plant_windows(table.take(rows))


def test_windows_with_a_gap_between_them_are_no_pair():
    table = steady(6).table
    windows = plant_windows(table.take([i for i in range(18) if i % 6 != 2]))
    assert windows.ahead(1).tolist() == [0, 2, 3]  # not from window 1 to window 3
    assert windows.ahead(2).tolist() == [2]


def test_windows_of_two_runs_are_no_pair():
    # The run b starts at the moment at which a ends.
    both = steady(8, runs=("a", "b"), chlorine_mg_l_mean={("PLC-2", i): i / 10 for i in range(8)})
    first = (both.table["window_start"].to_numpy() - np.datetime64("2026-12-01T08:00")) < np.timedelta64(120, "s")
    table = both.table.filter(pa.array((both.column("run_id") == "a") == first))
    assert plant_windows(table).ahead(1).tolist() == [0, 1, 2, 4, 5, 6]
    assert np.isnan(score(twin(), table)).all()  # 3 residuals in each run


def test_the_inputs_have_the_change_of_the_settings_and_the_dose_gap():
    state = np.full((1, 11), 0.4)
    state[0, STATE.index(INTAKE_PUMP)] = 1
    before = np.array([[float(r.default) for r in REGISTERS] + [0.0]])
    now = before.copy()
    now[0, SETTINGS.index("sp_dosing_rate_sp")] = 126  # g/h, so 35 mg/s into 35 L/s
    now[0, SETTINGS.index("safe_mode_any")] = 1
    row = dict(zip(INPUTS, inputs(state, before, now)[0], strict=True))
    assert row["sp_dosing_rate_sp"] == 126 and row["change of sp_dosing_rate_sp"] == 126 - 55
    assert row["safe_mode_any"] == row["change of safe_mode_any"] == 1 and row["change of sp_pressure_sp"] == 0
    assert row["dose gap"] == pytest.approx(1.0 - 0.4)
    assert row["dose gap before the change"] == pytest.approx(55 / 126 - 0.4)
    now[0, SETTINGS.index("sp_dosing_pump_mode")] = 0
    assert inputs(state, before, now)[0, INPUTS.index("dose gap")] == pytest.approx(-0.4)
    for pump, gaps in ((0.6, [-0.4, 55 / 126 - 0.4]), (0.5, [0, 0]), (0, [0, 0])):  # rollouts give parts of a pump
        state[0, STATE.index(INTAKE_PUMP)] = pump
        assert inputs(state, before, now)[0, -2:] == pytest.approx(gaps)


# Prediction

def test_a_rollout_feeds_back_its_own_prediction_and_uses_the_settings_of_every_step():
    artifact = twin({LEVEL: lambda x: x[LEVEL] * 1.0, PRESSURE: lambda x: x["sp_pressure_sp"] / 100,
                     "PLC-1 pressure_bar": lambda x: x["change of sp_pressure_sp"]})
    windows = plant_windows(steady(5, sp_pressure_sp={("PLC-3", 2): 220, ("PLC-3", 3): 230, ("PLC-3", 4): 230},
                                   tank_level_m_mean={("PLC-3", 1): 50.0}).table)
    settings = windows.settings[:, np.newaxis]
    states = rollout(artifact, windows.state[:1], settings)
    assert states.shape == (4, 1, 11)
    assert states[:, 0, STATE.index(LEVEL)].tolist() == [2, 4, 8, 16]  # the recorded 50 plays no part
    assert states[:, 0, STATE.index(PRESSURE)].tolist() == [2.1, 2.2, 2.3, 2.3]
    assert states[:, 0, STATE.index("PLC-1 pressure_bar")].tolist() == [0, 10, 10, 0]
    assert states[:, 0, STATE.index(CHLORINE)].tolist() == [1] * 4
    one = rollout(artifact, windows.state[:4], np.stack([windows.settings[:4], windows.settings[1:]]))
    assert (one[0] == predict(artifact, windows.state[:4], windows.settings[:4], windows.settings[1:])).all()


def test_chlorine_follows_the_dose_gaps_and_stands_still_without_flow():
    # The dose goes from 55 to 200 g/h, that is from 55 / 126 to 200 / 126 mg/L in the end.
    windows = plant_windows(steady(4, sp_dosing_rate_sp={("PLC-2", i): 200.0 for i in (1, 2, 3)}).table)
    for pump, expected in ((1.0, [1 + 0.1 * (200 / 126 - 1) + 0.2 * (55 / 126 - 1) + 0.01]), (0.0, [1.0])):
        trees = twin({INTAKE_PUMP: lambda x: x[INTAKE_PUMP], CHLORINE: lambda x: x[CHLORINE] * 0 + 0.01})
        artifact = {**trees, "gap_weights": np.array([0.1, 0.2])}
        state = windows.state[:1].copy()
        state[0, STATE.index(INTAKE_PUMP)] = pump
        for _ in (2, 3):  # from here on both gaps are the same
            expected.append(expected[-1] + pump * (0.3 * (200 / 126 - expected[-1]) + 0.01))
        chlorine = rollout(artifact, state, windows.settings[:, np.newaxis])[:, 0, STATE.index(CHLORINE)]
        assert chlorine == pytest.approx(expected, abs=1e-12)


def test_no_sensor_falls_below_0():
    artifact = twin({LEVEL: lambda x: x[LEVEL] * 0 - 0.4, PRESSURE: lambda x: x[LEVEL] * 0 - 1})
    windows = plant_windows(steady(5).table)
    states = rollout(artifact, windows.state[:1], windows.settings[:, np.newaxis])
    assert states[:, 0, STATE.index(LEVEL)] == pytest.approx([0.6, 0.2, 0, 0])
    assert states.min() == 0


# Scores

def test_a_score_is_the_residual_averaged_with_its_sign_over_4_windows():
    # The stub predicts no change, so a residual is the change of chlorine from window to window.
    chlorine = [1, 1.04, 1, 1.04, 1, 1, 0.92, 0.92, 0.92, 0.92, 0.92]
    snap = steady(11, runs=("run", "second"), chlorine_mg_l_mean={("PLC-2", i): v for i, v in enumerate(chlorine)})
    scores = score(twin(), snap.table)
    assert scores.shape == (66, 8)
    #                                 windows 0 to 3 lack one of the 4 residuals
    expected = [np.nan] * 4 + [0, 0.01, 0.02, 0.03, 0.02, 0.02, 0]
    for run in (0, 33):  # the average never reaches into the other run
        assert scores[run + 11:run + 22, SENSORS.index(CHLORINE)] == pytest.approx(expected, nan_ok=True)
    for i, sensor in enumerate(SENSORS):  # a PLC has a score for its own sensors only
        plc = snap.column("plc_id")[~np.isnan(scores[:, i])]
        assert set(plc) == {sensor.split()[0]} and len(plc) == 2 * 7


def test_a_missing_reading_gives_no_score_and_no_flag():
    snap = steady(12, chlorine_mg_l_mean={("PLC-2", 5): None})
    scores = score(twin(), snap.table)
    missing = np.isnan(scores[12:24, SENSORS.index(CHLORINE)])
    assert np.flatnonzero(missing).tolist() == [0, 1, 2, 3, 5, 6, 7, 8, 9]  # no residual for windows 5 and 6
    assert not flag(scores, {CHLORINE: inf}).any()
    expected = flags(snap, *(("run", "PLC-2", i) for i in (4, 10, 11)))
    assert (flag(scores, {CHLORINE: 0.0, PRESSURE: 5}) == expected).all()


def test_a_flag_needs_one_sensor_at_its_threshold():
    scores = np.full((4, 8), np.nan)
    scores[0, SENSORS.index(CHLORINE)], scores[1, SENSORS.index(CHLORINE)] = 0.5, 0.49
    scores[2, SENSORS.index(PRESSURE)], scores[3, SENSORS.index(LEVEL)] = 0.2, 9
    assert flag(scores, {CHLORINE: 0.5, PRESSURE: 0.2}).tolist() == [True, False, True, False]


# The fitted model

@pytest.fixture(scope="module")
def snapshots(tmp_path_factory):
    """Snapshots of short runs under the names of the splits."""
    folder, hmi = tmp_path_factory.mktemp("snapshots"), "10.0.1.10"
    known = [{**a, "src_ip": hmi} if a["type"] in ("reconnaissance", "command_flood") else a for a in FOUR]
    both = [*FOUR, attack("sensor_spoofing", start="52m", duration="6m", target="PLC-3")]
    for name, seeds, attacks in (("train", (41, 42), FOUR), ("sweep", (43, 44), None), ("validation", (45,), FOUR),
                                 ("validation_known_source", (45,), known), ("sweep_validation", (46,), None),
                                 ("trial", (47, 48), both)):
        tables, labels, run_ids = [], [], []
        for seed in seeds:
            cfg = config(seed=seed, duration="1h", attacks=attacks or [])
            run, safe_mode = (simulate(cfg), ()) if attacks else run_sweep(cfg)
            rows = build_rows(load_reference(CONFIG), [e for _, e in run.telemetry + run.modbus], safe_mode)
            tables.append(make_table(run.run_id, rows, run.attacks))
            labels += run.attacks
            run_ids.append(run.run_id)
        write_snapshot(folder / name, pa.concat_tables(tables), labels,
                       {"split": name, "seeds": list(seeds), "run_ids": run_ids})
    return folder


@pytest.fixture(scope="module")
def splits(snapshots):
    return baselines.load_snapshots(snapshots, m2.SPLITS)


@pytest.fixture(autouse=True)
def few_trees(monkeypatch):
    monkeypatch.setitem(m2.PARAMETERS, "max_iter", 10)


def test_the_same_training_gives_the_same_scores(splits, tmp_path):
    table = splits["validation"].table
    first, second = m2.fit(splits), m2.fit(splits)
    scores = score(first, table)
    assert np.array_equal(scores, score(second, table), equal_nan=True) and (scores > 0).any()
    again = [score(m2.fit(splits, state), table) for state in (0, 0, 1)]  # other training days
    assert np.array_equal(again[0], again[1], equal_nan=True)
    assert not np.array_equal(again[0], again[2], equal_nan=True)
    assert not np.array_equal(again[0], scores, equal_nan=True)

    joblib.dump(first, tmp_path / "m2.joblib")
    loaded = load(tmp_path / "m2.joblib")
    assert loaded["feature_version"] == FEATURE_VERSION and loaded["sklearn_version"]
    assert loaded["thresholds"] == {CHLORINE: inf, PRESSURE: inf}
    # 5 windows of the 3 PLCs, as the online trigger holds them, give the score of the last one. So do fewer windows.
    held = [plc * 120 + i for i in range(60, 65) for plc in range(3)]
    small = score(loaded, table.take(held))
    assert np.array_equal(small[-3:], scores[held[-3:]], equal_nan=True) and not np.isnan(small[-3:]).all(axis=1).any()
    assert np.isnan(small[:-3]).all() and np.isnan(score(loaded, table.take(held[:3]))).all()

    joblib.dump({**first, "feature_version": 0}, tmp_path / "old.joblib")
    with pytest.raises(ValueError, match="needs feature version 0"):
        load(tmp_path / "old.joblib")


def test_only_chlorine_and_ph_react_to_the_dose(splits):
    artifact = m2.fit(splits)
    windows = plant_windows(splits["sweep_validation"].table)
    state, before, now = windows.state[:-1], windows.settings[:-1], windows.settings[1:]
    expected = predict(artifact, state, before, now)

    def react(changed_state=(), **changed) -> set[str]:
        """The targets whose prediction changes with these values of the state or of the settings ahead."""
        other, ahead = state.copy(), now.copy()
        for name in changed_state:
            other[:, STATE.index(name)] += 0.3
        for name, value in changed.items():
            ahead[:, SETTINGS.index(name)] = value
        change = predict(artifact, other, before, ahead) - expected
        for name in set(changed_state) & set(AS_CHANGE):
            change[:, STATE.index(name)] -= 0.3  # the start of the change, not a reaction
        return {name for name, column in zip(STATE, np.abs(change).max(axis=0)) if column > 1e-9}

    assert react([CHLORINE, PH]) <= {CHLORINE, PH}
    assert react(sp_dosing_rate_sp=200) == {CHLORINE, PH}
    assert react(sp_dosing_pump_mode=0) <= {CHLORINE, PH, "PLC-2 pump_on"}
    assert PRESSURE in react(sp_pressure_sp=400)  # the test sees a reaction
    state[:, STATE.index(INTAKE_PUMP)] = 0  # in still water, no dose moves chlorine
    expected = predict(artifact, state, before, now)
    assert CHLORINE not in react(sp_dosing_rate_sp=200) and not set(DOSE) & set(artifact["inputs"][CHLORINE])
    for target in set(STATE) - {CHLORINE, PH, "PLC-2 pump_on"}:
        assert not CHEMISTRY & set(artifact["inputs"][target])


def test_the_trees_of_chlorine_learn_only_what_its_line_leaves_over():
    # Here chlorine follows the line exactly. So nothing is left over, and the rollout meets every value.
    doses, chlorine = np.random.default_rng(0).integers(0, 201, 60).astype(float), [1.0]
    for before, now in zip(doses, doses[1:]):
        chlorine.append(chlorine[-1] + 0.1 * (now / 126 - chlorine[-1]) + 0.2 * (before / 126 - chlorine[-1]))
    snap = steady(60, sp_dosing_rate_sp={("PLC-2", i): dose for i, dose in enumerate(doses)},
                  chlorine_mg_l_mean={("PLC-2", i): value for i, value in enumerate(chlorine)})
    artifact, windows = m2.fit({"train": snap, "sweep": snap}), plant_windows(snap.table)
    assert artifact["gap_weights"] == pytest.approx([0.1, 0.2])
    states = rollout(artifact, windows.state[:1], windows.settings[:, np.newaxis])
    assert states[:, 0, STATE.index(CHLORINE)] == pytest.approx(chlorine[1:])


def test_a_training_pair_has_the_settings_of_its_second_window():
    # The dose goes from 55 to 126 g/h in window 3. That is 1 mg/L in the end, and 55 g/h are 55 / 126.
    chlorine = [0.40, 0.41, 0.42, 0.53, 0.64, 0.75]
    step = steady(6, sp_dosing_rate_sp={("PLC-2", i): 126.0 for i in (3, 4, 5)},
                  chlorine_mg_l_mean={("PLC-2", i): value for i, value in enumerate(chlorine)})
    x, y = m2.training_pairs({"train": step, "sweep": steady(2)})
    assert x.shape == (5 + 1, len(INPUTS)) and y.shape == (5 + 1, len(STATE))
    names = (CHLORINE, "sp_dosing_rate_sp", "change of sp_dosing_rate_sp", "dose gap", "dose gap before the change")
    assert x[1:4, [INPUTS.index(name) for name in names]] == pytest.approx(np.array([
        [0.41, 55, 0, 55 / 126 - 0.41, 55 / 126 - 0.41],  # window 1 to 2
        [0.42, 126, 71, 1 - 0.42, 55 / 126 - 0.42],  # window 2 to 3, with the step
        [0.53, 126, 0, 1 - 0.53, 1 - 0.53]]))
    assert y[:5, STATE.index(CHLORINE)].tolist() == chlorine[1:]


def test_a_resample_draws_the_days_of_both_splits_with_replacement():
    def days(first: int) -> Snapshot:
        """4 days of 3 windows. The tank level tells which day it is."""
        return Snapshot(pa.concat_tables([steady(3, runs=(f"day {n}",), tank_level_m_mean={
            ("PLC-3", i): float(n) for i in range(3)}).table for n in range(first, first + 4)]), [], {})

    training, repeated = {"train": days(0), "sweep": days(4)}, {"train": 0, "sweep": 0}
    for state in range(5):
        levels = m2.training_pairs(training, state)[0][:, INPUTS.index(LEVEL)]
        for name, mine in (("train", levels[levels < 4]), ("sweep", levels[levels >= 4])):
            pairs = np.unique(mine, return_counts=True)[1]
            assert pairs.sum() == 4 * 2 and (pairs % 2 == 0).all()  # as many days as before, each of them whole
            repeated[name] += pairs.max() > 2
    assert min(repeated.values()) >= 3


def test_training_uses_attack_free_windows_of_train_and_sweep_only(splits):
    training = {name: splits[name] for name in ("train", "sweep")}  # the others are not there to be read
    x, y = m2.training_pairs(training)
    free, rows = attack_free(splits["train"]), splits["train"].table.select(["run_id", "window_start"]).to_pylist()
    windows = {(row["run_id"], row["window_start"]) for row in rows}
    windows -= {(row["run_id"], row["window_start"]) for row, is_free in zip(rows, free) if not is_free}
    pairs = sum((run, start + WINDOW) in windows for run, start in windows)
    assert len(x) == len(y) == pairs + 2 * 119 and 50 < pairs < 2 * 119  # the sweeps have no attack

    # Other values in the rows that are not attack-free change nothing.
    table = training["train"].table
    for name in ("chlorine_mg_l_mean", "tank_level_m_mean", "sp_dosing_rate_sp", "sp_intake_flow_sp"):
        wrong = np.where(free, table[name].to_numpy(), 77.0)
        table = table.set_column(table.schema.get_field_index(name), name, pa.array(wrong, from_pandas=True))
    training["train"] = training["train"]._replace(table=table)
    for one, other in zip((x, y), m2.training_pairs(training)):
        assert np.array_equal(one, other, equal_nan=True)


def test_serving_does_not_import_the_training_or_the_simulator():
    code = ("import sys, models.m2; sys.exit(any(name.split('.')[0] in ('training', 'evaluation', 'etl', 'simulator') "
            "for name in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


# Thresholds

def scores_of(snap: Snapshot, **values: dict[int, float]) -> np.ndarray:
    """Scores of 0, except in these windows. chlorine, pressure: window -> score."""
    scores, n = np.full((snap.table.num_rows, 8), np.nan), snap.table.num_rows // 3
    for name, (sensor, plc) in {"chlorine": (CHLORINE, 1), "pressure": (PRESSURE, 2)}.items():
        column = np.zeros(n)
        for window, value in values.get(name, {}).items():
            column[window] = value
        scores[plc * n:(plc + 1) * n, SENSORS.index(sensor)] = column
    return scores


@pytest.fixture(scope="module")
def half_a_day():
    return snapshot(windows=1440)


def test_the_threshold_search_goes_on_below_a_limit_that_is_exceeded(half_a_day):
    # A lost write: 51 windows with an even residual. A threshold of 5 cuts them into three alarms, 4.9 gives one.
    even = {**dict.fromkeys(range(100, 151), 4.9), 100: 5.0, 120: 5.0, 140: 5.0}
    scores = scores_of(half_a_day, chlorine=even, pressure={700: 3.0, 900: 2.0})
    chlorine = scores[:, SENSORS.index(CHLORINE)]
    assert m1.find_threshold(half_a_day, np.nan_to_num(chlorine), 4) == inf  # M1 gives up at the first score
    assert m2.lowest_thresholds(half_a_day, chlorine, "PLC-2", 2) == [inf, 4.9, 4.9]
    # 2 per day are 1 alarm for both sensors together. 4 per day are 2: one for each. 6 are 3: the pressure gives two.
    assert m2.find_thresholds(half_a_day, scores, (2, 4, 6)) == {
        2: {CHLORINE: inf, PRESSURE: inf}, 4: {CHLORINE: 4.9, PRESSURE: 3.0}, 6: {CHLORINE: 4.9, PRESSURE: 2.0}}


def test_a_threshold_flags_at_most_5_percent_of_the_attack_free_rows(half_a_day):
    for length, expected in ((72, 1.0), (73, 2.0)):  # 5% of 1440 is 72
        chlorine = {**dict.fromkeys(range(200, 200 + length), 1.0), 210: 2.0}
        scores = scores_of(half_a_day, chlorine=chlorine)
        assert m2.lowest_thresholds(half_a_day, scores[:, SENSORS.index(CHLORINE)], "PLC-2", 5)[1:] == [expected] * 5


def test_an_attack_does_not_count_as_a_false_alarm():
    snap = snapshot([record(6000, 6600)], windows=1440)  # windows 200 to 220
    scores = scores_of(snap, chlorine={205: 3.0, 206: 1.0, 900: 2.0})
    assert m2.find_thresholds(snap, scores, (0.5, 2)) == {
        0.5: {CHLORINE: 3.0, PRESSURE: inf}, 2: {CHLORINE: pytest.approx(1.0), PRESSURE: inf}}


def test_the_size_of_false_alarms_is_given_per_plc_that_can_raise_one():
    snap = snapshot([record(910, 1000)])  # PLC-2 is not attack-free in windows 30 to 43
    flagged = flags(snap, *(("run", "PLC-2", i) for i in (0, 1, 31)), ("run", "PLC-3", 5))
    assert m2.false_alarm_size(snap, flagged) == {
        "longest_min": 1, "flagged_share_of_attack_free_rows": {"PLC-2": 2 / 46, "PLC-3": 1 / 60}}


# Errors

def test_errors_use_the_pairs_of_the_baseline_and_the_settings_ahead(splits):
    validation = splits["validation"]
    for m2_errors, baseline in zip(errors(twin(), validation, (1, 2, 10)), baselines.persistence(validation)):
        assert (m2_errors["plc_id"], m2_errors["sensor"]) == (baseline["plc_id"], baseline["sensor"])
        assert m2_errors["persistence"] == pytest.approx(baseline["mae"], rel=1e-12)
        if m2_errors["sensor"] != "pressure_bar":  # the stub predicts no change
            assert m2_errors["m2"] == pytest.approx(baseline["mae"], rel=1e-12)

    # A pressure that follows its setpoint at once. The stub knows that, so it is right at every horizon.
    setpoint = {("PLC-3", i): 200.0 + 7 * (i % 5) for i in range(30)}
    snap = steady(30, sp_pressure_sp=setpoint, pressure_bar_mean={key: v / 100 for key, v in setpoint.items()})
    result = errors(twin({PRESSURE: lambda x: x["sp_pressure_sp"] / 100}), snap, (1, 3))[SENSORS.index(PRESSURE)]
    assert result["m2"] == {1: 0, 3: 0} and min(result["persistence"].values()) > 0.05


def test_physics_gives_the_window_means_of_the_plant(monkeypatch):
    monkeypatch.chdir(ROOT)
    states, settings = physics(126, lambda plant: plant.setpoints.update(dosing_rate_sp=0), 3)
    chlorine = states[:, STATE.index(CHLORINE)]
    decay = fmean(exp(-t / 60) for t in range(0, 30, 5))  # a time constant of 60 s, a reading every 5 s
    assert chlorine == pytest.approx([1, decay, decay * exp(-30 / 60), decay * exp(-1)], rel=1e-9)
    assert settings[:, SETTINGS.index("sp_dosing_rate_sp")].tolist() == [126, 0, 0, 0]
    assert (states[:, STATE.index("PLC-1 inflow_lps")] == 35).all() and (settings[:, -1] == 0).all()

    states, settings = physics(200, lambda plant: plant.enter_safe_mode("PLC-2"), 10)
    assert states[:, STATE.index("PLC-3 outflow_lps")] == pytest.approx([18] + [0.7 * 18] * 10)
    assert settings[:, SETTINGS.index("safe_mode_any")].tolist() == [0] + [1] * 10
    assert settings[:, SETTINGS.index("sp_dosing_rate_sp")].tolist() == [200] + [55] * 10

    states, _ = physics(55, lambda plant: plant.setpoints.update(dosing_rate_sp=200), 10, intake_on=False)
    for name in ("PLC-1 inflow_lps", "PLC-2 inflow_lps", INTAKE_PUMP, "PLC-2 pump_on"):  # the pump never starts
        assert (states[:, STATE.index(name)] == 0).all()

    result = against_physics(twin())  # a stub that predicts no change
    assert result["doses"][0][CHLORINE][10] == {"plant": pytest.approx(0, abs=0.01), "m2": pytest.approx(55 / 126)}
    for safe in result["safe_mode"].values():
        assert safe[CHLORINE][10]["m2"] == pytest.approx(200 / 126)  # the dose before safe mode
    assert list(result["doses_intake_stopped"]) == list(result["doses"])
    for still in result["doses_intake_stopped"].values():
        assert still[CHLORINE] == {h: {who: pytest.approx(55 / 126) for who in ("plant", "m2")} for h in (2, 10)}
    assert result["safe_mode"]["PLC-2"]["PLC-3 outflow_lps"][2] == {"plant": pytest.approx(12.6), "m2": 18}


# The command

def check_text(text: str, summary: dict) -> None:
    """The headline, the bullets, the persistence sentences and rows of every table have the numbers of the summary."""
    published, m1_result, rules = summary["m2"], summary["m1"], summary["static_rules"]
    validation, trial, days = published["validation"], published["trial"], summary["trial_days"]
    doses, still, safe_mode = (summary["against_physics"][k] for k in ("doses", "doses_intake_stopped", "safe_mode"))
    again = summary["resampled"][0]

    def spoofing(result, form="{detected} of {attacks}"):
        return form.format(**result["per_type"]["sensor_spoofing"])

    def malicious(result):
        return "{detected} of {attacks} (median time to detect {median_time_to_detect_s:.0f} s)".format(
            **result["per_type"]["malicious_setpoint"])

    def rate(result):
        return f"{result['false_alarms_per_day']:.1f}"

    def lower(h):
        return sum(r["m2"][h] < r["persistence"][h] for r in summary["errors"]["validation"])

    def largest(sensor, h):
        return max(abs(r[sensor][h]["m2"] - r[sensor][h]["plant"]) for part in (doses, still, safe_mode)
                   for r in part.values() if sensor in r)

    def span(values):
        return " to ".join(map(str, sorted({min(values), max(values)})))

    def flagged(split):
        shares = summary["false_alarms"][split]["flagged_share_of_attack_free_rows"]
        return f"{shares['PLC-2']:.1%} at PLC-2 and {shares['PLC-3']:.1%} at PLC-3 on `{split}`"

    def longest(split):
        return f"{summary['false_alarms'][split]['longest_min']:g} minutes on `{split}`"

    def row(*cells):
        return "| " + " | ".join(cells) + " |\n"

    def pairs(values, first, second, digits):
        return [f"{v[first]:.{digits}f} ({v[second]:.{digits}f})" for v in values]

    for expected in (
            f"M2 detects {spoofing(validation)} spoofing attacks on `validation`, at {rate(validation)} false alarms",
            f"The best static rule detects {max(spoofing(r, '{detected}') for r in rules['validation'].values())} of "
            f"them and M1 {spoofing(m1_result['validation'], '{detected}')}. On the {len(days)} days of `trial`, on "
            f"which nothing was chosen, M2 detects {spoofing(trial)} at {rate(trial)} false alarms",
            f"for {lower('1')} of 8 sensors at 1 window ahead, and for {lower('10')} of 8 at 10 windows ahead",
            f"{largest(CHLORINE, '2'):.3f} mg/L off after 2 windows and {largest(CHLORINE, '10'):.3f} mg/L after 10.",
            f"{largest(OUTFLOW, '2'):.2f} L/s of outflow after 2 windows",
            f"detects {malicious(rules['validation'][baselines.SETPOINT])}, M2 {malicious(validation)}. On `trial`, the "
            f"rule detects {malicious(rules['trial'][baselines.SETPOINT])}, M2 {malicious(trial)}. What",
            f"The longest one: {longest('validation')}, {longest('trial')}.",
            f"{flagged('validation')}, {flagged('trial')}.",
            f"On single days: {span([day['false_alarms'] for day in days])} false alarms, and "
            f"{span([day['spoofing']['detected'] for day in days])} of 2 spoofing attacks",
            "On `validation`:\n\n" + baselines.detection_table(
                {"M2": validation, "M1": m1_result["validation"], **rules["validation"]}),
            "address of the HMI:\n\n" + baselines.detection_table(
                {"M2": published["validation_known_source"], "M1": m1_result["validation_known_source"],
                 **rules["validation_known_source"]}),
            "`validation` too.\n\n" + baselines.detection_table(
                {"M2": trial, "M1": m1_result["trial"], **rules["trial"]}),
            *(before + baselines.detection_table(
                {f"M2, at most {k} per day": r[split] for k, r in summary["at_limits"].items()})
              for split, before in (("validation", "On `validation`:\n\n"),
                                    ("validation_known_source", "with the same thresholds:\n\n"))),
            *(f"| {k} per day | {r['thresholds'][CHLORINE]:.4f} |" for k, r in summary["at_limits"].items()),
            row("random state 0", *(f"{again['thresholds'][sensor]:.4f}" for sensor in (CHLORINE, PRESSURE)), *(
                cell for split in ("validation", "trial")
                for cell in (spoofing(again[split], "{detected}/{attacks}"), rate(again[split])))),
            *(row(r["plc_id"], f"`{r['sensor']}`", *pairs(
                [{"m2": r["m2"][h], "persistence": r["persistence"][h]} for h in r["m2"]], "m2", "persistence", 4))
              for by_sensor in summary["errors"].values() for r in by_sensor),
            row("200", *(cell for part in (doses, still) for cell in pairs(
                part["200"][CHLORINE].values(), "m2", "plant", 3))),
            row("PLC-2", *pairs(safe_mode["PLC-2"][CHLORINE].values(), "m2", "plant", 3),
                *pairs(safe_mode["PLC-2"][OUTFLOW].values(), "m2", "plant", 1))):
        assert expected in text

    sentences = re.findall("M2 is not better than persistence for .*", text)
    for sentence, by_sensor in zip(sentences, summary["errors"].values(), strict=True):
        places = re.findall(r"`(\w+)` at (PLC-\d) \(([\d, ]+) ahead", sentence)
        named = {(sensor, plc, h) for sensor, plc, ahead in places for h in ahead.split(", ")}
        assert named == {(r["sensor"], r["plc_id"], h) for r in by_sensor for h in r["m2"]
                         if r["m2"][h] >= r["persistence"][h]}


def test_the_command_writes_results_and_an_mlflow_run(snapshots, splits, tmp_path, monkeypatch, capsys):
    import mlflow

    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "hunter2")
    monkeypatch.setattr(m2, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(m2, "OUT", tmp_path / "m2")
    monkeypatch.setattr(m2, "RESAMPLES", range(1))
    assert m2.LIMIT == 1  # the published one
    monkeypatch.setattr(m2, "LIMIT", 48)  # two false alarms in the hour of validation
    monkeypatch.setattr(m2, "LIMITS", (24, 48))
    find, chosen_on = m2.find_thresholds, []
    monkeypatch.setattr(m2, "find_thresholds", lambda snap, *rest: chosen_on.append(snap.table) or find(snap, *rest))
    readme, given = m2.readme, []
    monkeypatch.setattr(m2, "readme", lambda *args: given.append(args) or readme(*args))
    m2.main([])
    output = capsys.readouterr()
    assert len(chosen_on) == 2 and all(table == splits["validation"].table for table in chosen_on)  # never on trial

    summary, text = json.loads((tmp_path / "m2/summary.json").read_text()), (tmp_path / "m2/README.md").read_text()
    assert "{" not in text and "| nan" not in text and "\u2014" not in text
    assert summary["mlflow_run_id"] in output.out and "hunter2" not in output.out + output.err + text
    assert set(summary["snapshots"]) == set(m2.SPLITS)
    for split in m2.VALIDATION:
        assert summary["m2"][split] == summary["at_limits"]["48"][split]
    rules = {name: result["detected"] for name, result in summary["static_rules"]["validation"].items()}
    assert rules[baselines.SETPOINT] == 1 and rules[baselines.ANY_COMMAND] == 2
    assert summary["m2"]["trial"]["per_type"]["sensor_spoofing"]["attacks"] == 4 and len(summary["trial_days"]) == 2
    assert sum(day["false_alarms"] for day in summary["trial_days"]) == summary["m2"]["trial"]["false_alarms"]
    assert [r["random_state"] for r in summary["resampled"]] == [0]

    client = mlflow.MlflowClient(f"file:{tmp_path / 'mlruns'}")
    run = client.get_run(summary["mlflow_run_id"])
    assert client.get_experiment(run.info.experiment_id).name == "m2" and run.info.status == "FINISHED"
    assert run.data.params["sweep_seeds"] == "[43, 44]"
    assert run.data.params["training_pairs"] == str(len(m2.training_pairs(splits)[0]))
    artifact = load(client.download_artifacts(run.info.run_id, "model/m2.joblib", str(tmp_path)))
    found = flag(score(artifact, splits["trial"].table), artifact["thresholds"])
    assert baselines.detection_metrics(splits["trial"], found) == summary["m2"]["trial"]
    assert m2.false_alarm_size(splits["trial"], found) == summary["false_alarms"]["trial"]

    check_text(text, summary)
    trained = m1.fit(splits["train"])
    limit = m1.at_limits(trained, splits, (m1.LIMIT,))[m1.LIMIT]["threshold"]
    assert summary["m1"]["trial"] == baselines.detection_metrics(
        splits["trial"], m1.score(trained, splits["trial"].table) >= limit)
    assert summary["static_rules"]["trial"] == {
        name: baselines.detection_metrics(splits["trial"], by_rule)
        for name, by_rule in baselines.static_rules(splits["trial"]).items()}
    for split, horizons in (("validation", baselines.HORIZONS), ("sweep_validation", m2.SWEEP_HORIZONS)):
        assert json.loads(json.dumps(errors(artifact, splits[split], horizons))) == summary["errors"][split]
    drawn = m2.fit(splits, 0)
    limits = find(splits["validation"], score(drawn, splits["validation"].table), (48,))[48]
    for split in ("validation", "trial"):
        again = baselines.detection_metrics(splits[split], flag(score(drawn, splits[split].table), limits))
        assert again == summary["resampled"][0][split]
    (_, results, _), = given  # and the text for a model that finds no malicious setpoint
    results["m2"]["validation"]["per_type"]["malicious_setpoint"].update(detected=0, median_time_to_detect_s=None)
    assert "s), M2 0 of 1. On `trial`" in readme(*given[0])

    # A failed upload leaves the old results complete.
    def fail(*_):
        raise OSError("upload failed")

    before = {path.name: path.read_bytes() for path in (tmp_path / "m2").iterdir()}
    monkeypatch.setattr(mlflow, "log_artifacts", fail)  # the last one
    with pytest.raises(SystemExit) as exit_info:
        m2.main([])
    assert exit_info.value.code == 2 and capsys.readouterr().err.endswith("error: upload failed\n")
    assert {path.name: path.read_bytes() for path in (tmp_path / "m2").iterdir()} == before


def test_missing_sweeps_are_a_one_line_error_with_the_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    monkeypatch.setattr(m2, "SNAPSHOTS", tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        m2.main([])
    err = capsys.readouterr().err.splitlines()[-1]
    assert exit_info.value.code == 2 and err.startswith("error: ")
    assert "python -m etl split train sweep validation validation_known_source trial sweep_validation" in err


def test_no_password_of_an_mlflow_address_is_printed(monkeypatch, capsys):
    import mlflow
    from mlflow.exceptions import MlflowException

    def fail(*_):
        raise MlflowException("403 for url: http://user:hunter2@host/m2.joblib")

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:1")
    monkeypatch.setattr(mlflow, "set_experiment", lambda name: None)
    monkeypatch.setattr(m2, "load_snapshots", fail)
    with pytest.raises(SystemExit) as failed:
        m2.main([])
    monkeypatch.setitem(sys.modules, "mlflow", None)  # an import would fail, so the refusal comes before any request
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://user:hunter2@localhost:1")
    with pytest.raises(SystemExit) as refused:
        m2.main([])
    out, err = capsys.readouterr()
    assert failed.value.code == refused.value.code == 2 and err.count("\n") == 2 and "hunter2" not in out + err
    assert "MLflow does not answer or refused" in err and "MLFLOW_TRACKING_PASSWORD" in err
