"""Tests for M3 (attack classifier) and serving isolation of models/m1.py and models/m3.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pytest
from sklearn.metrics import f1_score

from common.reference import Reference
from common.registers import REGISTERS
from common.schemas import PLC_FOR_STAGE, STAGE_FIELDS, AttackRecord, AttackType
from etl.snapshots import NORMAL, Snapshot, make_table
from evaluation.m3 import (
    SPOOFING, changed_recently, longest_hold, missed_spoofing, per_alarm, reliability, rules,
)
from features.windows import FEATURE_VERSION, build_rows
from models import load
from models import m2 as m2_serving
from models import m3 as m3_serving
from tests.test_etl import record
from tests.test_evaluation import PLCS, flags
from tests.test_features import LEVEL_STOP, at, command
from tests.test_m2 import steady
from training import m1 as m1_train
from training import m2 as m2_train
from training import m3 as m3_train

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning:mlflow")
REPO = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {"training", "evaluation", "etl", "simulator"}
SCALES = {"PLC-2 chlorine_mg_l": 0.005, "PLC-3 pressure_bar": 0.01}
CHLORINE, PRESSURE = (m2_serving.SENSORS.index(name) for name in SCALES)
RANGES = m3_serving.default_operator_ranges()
SCAN, SETPOINT, FLOOD = (kind.value for kind in (
    AttackType.RECONNAISSANCE, AttackType.MALICIOUS_SETPOINT, AttackType.COMMAND_FLOOD))
COMMANDS = (*(name for name in m3_serving.MODBUS_FEATURES if name != "writes"), "writes_single", "writes_multiple",
            "unknown_source_commands", *m3_serving.CONTEXT_FEATURES)


def everywhere(table: pa.Table, **values) -> pa.Table:
    """The table with these values in every row, or with one value per row: column -> value(s)."""
    for name, value in values.items():
        column = pa.array(np.broadcast_to(np.asarray(value, dtype=float), table.num_rows))
        table = table.set_column(table.schema.get_field_index(name), name, column)
    return table


def plant(windows=20, runs=("run",), attacks=(), **changes) -> Snapshot:
    """The plant of steady(), with no command in any window. changes: feature -> {(PLC, window): value}."""
    snap = steady(windows, runs, attacks, **{name: v for name, v in changes.items() if name not in COMMANDS})
    columns = {}
    for name in COMMANDS:
        column = np.zeros((len(runs), len(PLCS), windows))
        for (plc, i), value in changes.get(name, {}).items():
            column[:, PLCS.index(plc), i] = value
        columns[name] = column.ravel()
    return snap._replace(table=everywhere(snap.table, **columns))


def feature(snap: Snapshot, name: str, plc: str, operator_ranges=RANGES) -> list[float]:
    """One input of every window of a PLC, without M2."""
    values = m3_serving.matrix(snap.table, (name,), operator_ranges=operator_ranges)[:, 0]
    return values[snap.column("plc_id") == plc].tolist()


def _synthetic_snapshot(runs: int = 25, windows_per_run: int = 14, seed: int = 0) -> tuple[Snapshot, np.ndarray]:
    """Multi-run snapshot covering pump on/off, safe mode, maintenance, lost telemetry (readings==0),
    lost writes, settling windows, and all 5 classes (spoofing on PLC-2 only, unknown_source_commands==0).

    Setpoints change at PLC-2 in window 6 (attack) and 7 (back) and at PLC-3 in window 9 (operator). A high residual
    without a change (PLC-2, window 4) is a lost write and normal.
    """
    rng = np.random.default_rng(seed)
    plcs = sorted(PLC_FOR_STAGE.values())
    t0 = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
    unique_sensors = sorted({s for fields in STAGE_FIELDS.values() for s in fields})
    rows: dict[str, list] = {
        "run_id": [], "plc_id": [], "window_start": [], "label": [], "attack_id": [],
        "reads": [], "writes_single": [], "writes_multiple": [], "exceptions": [],
        "sources": [], "unknown_source_commands": [], "registers": [], "new_source_registers": [],
        "write_gap_min_s": [], "unplanned_writes": [], "in_maintenance": [],
        "safe_mode": [], "safe_mode_any": [],
        "readings": [], "telemetry_age_s": [], "pump_on_mean": [], "pump_on_last": [],
        "sp_dosing_rate_sp": [], "sp_intake_flow_sp": [], "sp_level_start_sp": [],
        "sp_level_stop_sp": [], "sp_pressure_sp": [],
        "sp_intake_pump_mode": [], "sp_dosing_pump_mode": [], "sp_outflow_pump_mode": [],
        **{f"{s}_mean": [] for s in unique_sensors},
        **{f"{s}_last": [] for s in unique_sensors},
    }
    m2_scores, attacks = [], []
    for r in range(runs):
        run_id = f"run-{r}"
        dose, flow, start_level, stop_level, pressure_sp = (
            float(base + rng.integers(-2, 3)) for base in (55, 350, 250, 400, 210))
        attacks.append(AttackRecord(attack_id=f"{run_id}-spoof", run_id=run_id, attack_type=AttackType.SENSOR_SPOOFING,
                                    start_ts=t0 + timedelta(seconds=30 * 7), end_ts=t0 + timedelta(seconds=30 * 8), target_plc="PLC-2", src_ip="10.0.1.20"))
        attacks.append(AttackRecord(attack_id=f"{run_id}-mal", run_id=run_id, attack_type=AttackType.MALICIOUS_SETPOINT,
                                    start_ts=t0 + timedelta(seconds=30 * 6), end_ts=t0 + timedelta(seconds=30 * 7), target_plc="PLC-2", src_ip="10.0.1.20"))
        attacks.append(AttackRecord(attack_id=f"{run_id}-recon", run_id=run_id, attack_type=AttackType.RECONNAISSANCE,
                                    start_ts=t0 + timedelta(seconds=30 * 5), end_ts=t0 + timedelta(seconds=30 * 6), target_plc="PLC-1", src_ip="10.0.1.10"))
        attacks.append(AttackRecord(attack_id=f"{run_id}-flood", run_id=run_id, attack_type=AttackType.COMMAND_FLOOD,
                                    start_ts=t0 + timedelta(seconds=30 * 8), end_ts=t0 + timedelta(seconds=30 * 9), target_plc="PLC-3", src_ip="10.0.1.10"))
        for w in range(windows_per_run):
            ts = t0 + timedelta(seconds=30 * w)
            for p in plcs:
                label = m3_serving.NORMAL
                atk_id = None
                reads, ws, wm, exc, regs, nsr, wgap, unw = 15, 0, 0, 0, 1, 0, 3600.0, 0
                maint = int(w == 1)
                safe = int(w == 2)
                pump_on = 0.0 if w == 3 else 1.0  # pump off at w=3 (attack-free pairs 2->3 and 3->4), on otherwise
                n_readings, age = 6, 2.0
                sp_dose = dose if p == "PLC-2" else np.nan
                sp_flow, sp_lstart, sp_lstop = (
                    (flow, start_level, stop_level) if p == "PLC-1" else (np.nan, np.nan, np.nan))
                sp_press = pressure_sp + 5 * (w >= 9) if p == "PLC-3" else np.nan
                cl = float(0.45 + rng.normal(0, 0.01)) if p == "PLC-2" else np.nan
                ph = float(7.2 + rng.normal(0, 0.01)) if p == "PLC-2" else np.nan
                pr = float((0.4 if p == "PLC-1" else 2.1) + rng.normal(0, 0.01)) if p in ("PLC-1", "PLC-3") else np.nan
                inflow = float(20.0 + rng.normal(0, 0.1)) if p in ("PLC-1", "PLC-2") else np.nan
                outflow = float(18.0 + rng.normal(0, 0.1)) if p == "PLC-3" else np.nan
                level = float(3.2 + rng.normal(0, 0.01)) if p == "PLC-3" else np.nan
                m2_row = [np.nan] * len(m2_serving.SENSORS)
                if p == "PLC-2":
                    m2_row[m2_serving.SENSORS.index("PLC-2 chlorine_mg_l")] = float(rng.uniform(0.001, 0.004))
                elif p == "PLC-3":
                    m2_row[m2_serving.SENSORS.index("PLC-3 pressure_bar")] = float(rng.uniform(0.002, 0.008))

                if w == 4 and p == "PLC-2":  # lost write
                    m2_row[CHLORINE] = 0.035
                if w == 13:  # lost telemetry (readings == 0, NaN M2 score)
                    n_readings, age, cl, ph, pr, inflow, outflow, level = 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
                    m2_row = [np.nan] * len(m2_serving.SENSORS)
                elif w == 5 and p == "PLC-1":
                    label, atk_id = AttackType.RECONNAISSANCE.value, f"{run_id}-recon"
                    reads, regs, nsr = 300, 50, 50
                elif w == 6 and p == "PLC-2":
                    label, atk_id = AttackType.MALICIOUS_SETPOINT.value, f"{run_id}-mal"
                    sp_dose, cl = 180.0, 1.35
                    m2_row[m2_serving.SENSORS.index("PLC-2 chlorine_mg_l")] = 0.08  # 16x scale transient
                elif w == 7 and p == "PLC-2":
                    label, atk_id = AttackType.SENSOR_SPOOFING.value, f"{run_id}-spoof"
                    m2_row[m2_serving.SENSORS.index("PLC-2 chlorine_mg_l")] = 0.035  # 7x scale
                elif w == 8 and p == "PLC-3":
                    label, atk_id = AttackType.COMMAND_FLOOD.value, f"{run_id}-flood"
                    ws, unw, wgap = 250, 250, 0.02

                rows["run_id"].append(run_id)
                rows["plc_id"].append(p)
                rows["window_start"].append(np.datetime64(ts.replace(tzinfo=None)))
                rows["label"].append(label)
                rows["attack_id"].append(atk_id)
                rows["reads"].append(reads)
                rows["writes_single"].append(ws)
                rows["writes_multiple"].append(wm)
                rows["exceptions"].append(exc)
                rows["sources"].append(1)
                rows["unknown_source_commands"].append(0)
                rows["registers"].append(regs)
                rows["new_source_registers"].append(nsr)
                rows["write_gap_min_s"].append(wgap)
                rows["unplanned_writes"].append(unw)
                rows["in_maintenance"].append(maint)
                rows["safe_mode"].append(safe)
                rows["safe_mode_any"].append(safe)
                rows["readings"].append(n_readings)
                rows["telemetry_age_s"].append(age)
                rows["pump_on_mean"].append(pump_on)
                rows["pump_on_last"].append(pump_on)
                rows["sp_dosing_rate_sp"].append(sp_dose)
                rows["sp_intake_flow_sp"].append(sp_flow)
                rows["sp_level_start_sp"].append(sp_lstart)
                rows["sp_level_stop_sp"].append(sp_lstop)
                rows["sp_pressure_sp"].append(sp_press)
                rows["sp_intake_pump_mode"].append(1.0 if p == "PLC-1" else np.nan)
                rows["sp_dosing_pump_mode"].append(1.0 if p == "PLC-2" else np.nan)
                rows["sp_outflow_pump_mode"].append(1.0 if p == "PLC-3" else np.nan)
                for s, val in (("chlorine_mg_l", cl), ("inflow_lps", inflow), ("outflow_lps", outflow),
                               ("ph", ph), ("pressure_bar", pr), ("tank_level_m", level)):
                    rows[f"{s}_mean"].append(val)
                    rows[f"{s}_last"].append(val)
                m2_scores.append(m2_row)
    return Snapshot(pa.table(rows), attacks, {"split": "synthetic"}), np.asarray(m2_scores, dtype=float)


@pytest.mark.parametrize("module", ["models.m1", "models.m3"])
def test_serving_modules_do_not_transitively_import_offline_packages(module: str):
    code = (
        f"import sys, {module}; "
        f"bad = sorted({FORBIDDEN_IMPORTS!r} & {{m.split('.')[0] for m in sys.modules}}); "
        f"assert not bad, f'forbidden transitive imports: {{bad}}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_feature_list_excludes_labels_and_shortcuts():
    forbidden = {"label", "attack_id", "unknown_source_commands", "sources", "plc_id"}
    assert not (forbidden & set(m3_serving.FEATURES))


def test_models_load_rejects_wrong_feature_version(tmp_path):
    path = tmp_path / "m3.joblib"
    joblib.dump({"feature_version": FEATURE_VERSION + 1}, path)
    with pytest.raises(ValueError, match="feature version"):
        load(path)


def test_derived_features_exact_math_guards_and_frozen_ranges():
    snap = plant(3, sp_dosing_rate_sp={("PLC-2", 1): 180}, sp_dosing_pump_mode={("PLC-2", 2): 0},
                 writes_single={("PLC-1", 0): 3, ("PLC-2", 1): 2}, writes_multiple={("PLC-1", 0): 1, ("PLC-3", 2): 5})
    m2_s = np.full((9, len(m2_serving.SENSORS)), 9.0)  # 9: a sensor that is not used here
    m2_s[3:6, CHLORINE] = 0.035, 0.200, np.nan  # / 0.005 = 7.0, and 40.0 is capped at 12.0
    m2_s[6:9, PRESSURE] = 0.050, 0.120, np.nan  # / 0.010 = 5.0, and exactly 12.0

    d = m3_serving.derived_features(snap.table, m2_s, SCALES, operator_ranges=RANGES, m2_cap=12.0)
    assert d["writes"].tolist() == [4, 0, 0, 0, 2, 0, 0, 0, 5]
    assert d["sp_out_of_range"].tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0]  # operators change no mode: it has no range
    nan = np.nan
    assert d["m2_alarm_norm"] == pytest.approx([nan, nan, nan, 7, 12, nan, 5, 12, nan], nan_ok=True)

    # Custom frozen operator_ranges overrides live REGISTERS
    wide = {**RANGES, "dosing_rate_sp": (0, 200)}
    assert not m3_serving.derived_features(snap.table, m2_s, SCALES, operator_ranges=wide)["sp_out_of_range"].any()

    # Missing required M2 / operator_ranges inputs must raise, not silently return zeros/NaNs
    with pytest.raises(ValueError, match="m2_scores"):
        m3_serving.matrix(snap.table, m3_serving.FEATURES, m2_scores=None, m2_scales=SCALES, operator_ranges=RANGES)
    for name in ("sp_out_of_range", "sensor_out_of_reach"):
        with pytest.raises(ValueError, match="operator_ranges"):
            m3_serving.matrix(snap.table, (name,), operator_ranges=None)


def test_out_of_reach_is_0_for_what_operator_setpoints_lead_to():
    doses, flows, pressures = range(45, 66, 5), range(320, 381, 10), range(200, 231)
    chlorine = [dose / 3.6 / (flow / 10) for dose in doses for flow in flows]  # g/h to mg/s, 0.1 L/s to L/s
    snap = plant(len(chlorine), chlorine_mg_l_mean={("PLC-2", i): value for i, value in enumerate(chlorine)},
                 pressure_bar_mean={**{("PLC-3", i): 2.1 for i in range(len(chlorine))},
                                    **{("PLC-3", i): value / 100 for i, value in enumerate(pressures)}})
    for pump in (0, 1):
        for safe_mode in (0, 1):
            state = snap._replace(table=everywhere(
                snap.table, pump_on_last=pump, safe_mode=safe_mode, safe_mode_any=safe_mode))
            for plc in PLCS:  # PLC-1 reads 1 bar and has no alarm sensor
                assert feature(state, "sensor_out_of_reach", plc) == pytest.approx([0] * len(chlorine), abs=1e-12)


def test_out_of_reach_is_the_distance_in_widths_of_the_range():
    # Chlorine: 45 g/h into 38 L/s to 65 g/h into 32 L/s. Pressure: 2.0 to 2.3 bar.
    low, high = 45 / 3.6 / 38, 65 / 3.6 / 32
    attack = 180 / 3.6 / 35  # 180 g/h at the normal flow
    values = [attack, 0.9, 0.25, None]  # 0.9 and 0.25 lie inside the safe band
    snap = plant(4, chlorine_mg_l_mean=dict(zip([("PLC-2", i) for i in range(4)], values)),
                 pressure_bar_mean=dict(zip([("PLC-3", i) for i in range(4)], [2.6, 1.85, 2.9, None])))
    assert feature(snap, "sensor_out_of_reach", "PLC-1") == [0] * 4
    assert feature(snap, "sensor_out_of_reach", "PLC-2") == pytest.approx(
        [(attack - high) / (high - low), (0.9 - high) / (high - low), (low - 0.25) / (high - low), 0])
    assert feature(snap, "sensor_out_of_reach", "PLC-3") == pytest.approx([1, 0.5, 2, 0])
    # The bounds come from the ranges in the artifact, not from the live registers.
    wide = {**RANGES, "dosing_rate_sp": (0, 200), "pressure_sp": (100, 400)}
    assert not any(feature(snap, "sensor_out_of_reach", plc, wide) != [0] * 4 for plc in PLCS)


def two_runs() -> pa.Table:
    """60 windows of run a and 45 of run b, which starts when a ends, with other setpoints from its first window on."""
    dose = {("PLC-2", i): 60 for i in range(7, 50)} | {("PLC-2", i): 50 for i in range(50, 60)}
    a = plant(60, ("a",), sp_dosing_rate_sp=dose, sp_pressure_sp={("PLC-3", 12): 220},
              sp_level_start_sp={("PLC-1", i): 240 for i in range(55, 60)}).table
    b = plant(105, ("b",), sp_pressure_sp={("PLC-3", i): 215 for i in range(63, 105)}).table
    later = b["window_start"].to_numpy() >= a["window_start"].to_numpy().max() + np.timedelta64(30, "s")
    return pa.concat_tables([a, b.filter(pa.array(later))])


def test_windows_since_a_change_count_time_within_the_run_and_the_plc():
    table = two_runs()
    since, run, plc = m3_serving.since_change(table), table["run_id"].to_numpy(), table["plc_id"].to_numpy()

    def of(name, which) -> list[float]:
        return since[(run == name) & (plc == which)].tolist()

    assert of("a", "PLC-1") == [40] * 55 + [0, 1, 2, 3, 4]
    assert of("a", "PLC-2") == [40] * 7 + list(range(40)) + [40] * 3 + list(range(10))
    assert of("a", "PLC-3") == [40] * 12 + [0] + list(range(40)) + [40] * 7  # 12: there and 13: back
    assert of("b", "PLC-1") == of("b", "PLC-2") == [40] * 45  # what happened in a does not count, nor does its end
    assert of("b", "PLC-3") == [40] * 3 + list(range(40)) + [40] * 2

    order = np.random.default_rng(3).permutation(table.num_rows)
    assert (m3_serving.since_change(table.take(order)) == since[order]).all()
    kept = np.flatnonzero((run == "b") | ~np.isin(np.arange(table.num_rows) % 60, range(20, 25)))  # windows are missing
    assert (m3_serving.since_change(table.take(kept)) == since[kept]).all()


def test_every_setpoint_and_pump_mode_counts_as_a_change():
    for r in REGISTERS:
        table = plant(20, **{f"sp_{r.name}": {(r.plc, i): r.default - 1 for i in range(10, 20)}}).table
        expected = {plc: [40] * 20 for plc in PLCS} | {r.plc: [40] * 10 + list(range(10))}
        assert m3_serving.since_change(table).tolist() == sum(expected.values(), []), r.name


def test_safe_mode_counts_as_a_change_if_it_changes_a_setpoint():
    # The real features: an operator writes in window 3, safe mode lasts from window 10 to 20, then another write.
    events = [command(95, value=60), command(100, "PLC-1", LEVEL_STOP, 400),  # 400 is in force already
              command(155, value=60), command(760, value=50), command(899)]
    safe_mode = [(plc, at(300 if on else 600), on) for on in (True, False) for plc in ("PLC-2", "PLC-3")]
    table = make_table("run", build_rows(Reference(assets=[]), [command(0), *events], safe_mode), [])
    assert table["safe_mode"].to_pylist()[30:60] == [0] * 10 + [1] * 10 + [0] * 10
    since = m3_serving.since_change(table).reshape(3, 30).tolist()
    assert since[1] == [40] * 3 + list(range(7)) + list(range(15)) + list(range(5))  # back to 55 g/h in window 10
    assert since[0] == since[2] == [40] * 30  # PLC-3 enters safe mode with the defaults in force


def test_a_window_needs_the_rows_of_41_windows_or_of_its_run_so_far():
    table = two_runs()
    windows = m2_serving.plant_windows(table)

    def inputs(rows: np.ndarray) -> np.ndarray:
        scores = np.random.default_rng(1).random((table.num_rows, len(m2_serving.SENSORS)))  # of the whole table
        return m3_serving.matrix(table.take(rows), m3_serving.FEATURES, scores[rows], SCALES, RANGES)

    whole = inputs(np.arange(table.num_rows))
    assert m3_serving.NEEDED == 41
    for i in range(len(windows.run)):
        mine = np.flatnonzero(windows.run == windows.run[i])
        held = windows.rows[mine[(mine <= i) & (mine > i - m3_serving.NEEDED)]].ravel()
        assert np.array_equal(inputs(held)[-3:], whole[windows.rows[i]], equal_nan=True)


def test_sample_weights_and_brier_multiclass():
    y = np.array([0] * 16 + [1])  # 16 normal, 1 recon -> fourth root of 16/1 = 2.0
    sw = m3_train.sample_weights(y)
    assert sw.tolist() == pytest.approx([1.0] * 16 + [2.0])

    probs = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0]])
    # row 0 err = 0; row 1 true=1 -> (0.5-0)^2 + (0.5-1)^2 = 0.5 -> mean = 0.25
    assert m3_train.brier_multiclass(np.array([0, 1]), probs) == pytest.approx(0.25)


def test_oof_signals_enforces_run_isolation_sweep_and_p90_on_attack_free(monkeypatch):
    snap, _ = _synthetic_snapshot(runs=4, windows_per_run=10, seed=3)
    sweep_marker = Snapshot(snap.table.slice(0, 3), [], {"split": "sweep_marker"})
    seen_pairs = []

    def fake_m1_fit(tr_snap):
        return {"tr_runs": set(tr_snap.column("run_id"))}

    def fake_m1_score(art, table):
        va_runs = set(table["run_id"].to_numpy())
        assert not (art["tr_runs"] & va_runs), "in-sample leakage detected!"
        seen_pairs.append((art["tr_runs"], va_runs))
        return np.zeros(table.num_rows)

    def fake_m2_fit(snaps):
        assert snaps["sweep"] is sweep_marker, "must pass sweep snapshot to m2_train.fit"
        return {"tr_runs": set(snaps["train"].column("run_id"))}

    def fake_m2_score(art, table):
        va_runs = set(table["run_id"].to_numpy())
        assert not (art["tr_runs"] & va_runs), "in-sample leakage detected!"
        # Put huge 999.0 on non-normal rows and 0..99 ramp on normal rows so p90 is distinguishable from p50/p99
        out = np.full((table.num_rows, len(m2_serving.SENSORS)), np.nan)
        labels = table["label"].to_numpy()
        normal_idx = np.flatnonzero(labels == m3_serving.NORMAL)
        attack_idx = np.flatnonzero(labels != m3_serving.NORMAL)
        cl_idx = m2_serving.SENSORS.index("PLC-2 chlorine_mg_l")
        out[normal_idx, cl_idx] = np.linspace(0.0, 1.0, len(normal_idx))
        out[attack_idx, cl_idx] = 999.0
        return out

    monkeypatch.setattr(m3_train.m1_train, "fit", fake_m1_fit)
    monkeypatch.setattr(m3_train, "m1_score", fake_m1_score)
    monkeypatch.setattr(m3_train.m2_train, "fit", fake_m2_fit)
    monkeypatch.setattr(m3_train, "m2_score", fake_m2_score)

    oof_m1, oof_m2, scales = m3_train.oof_signals(snap, sweep_marker, n_splits=4)
    assert len(seen_pairs) == 4
    assert not np.isnan(oof_m1).any()
    # Exact p90 on attack_free rows (excluding attack 999.0 and settling windows)
    from etl.snapshots import attack_free
    cl_idx = m2_serving.SENSORS.index("PLC-2 chlorine_mg_l")
    expected_p90 = float(np.percentile(oof_m2[attack_free(snap), cl_idx], 90))
    expected_p50 = float(np.percentile(oof_m2[attack_free(snap), cl_idx], 50))
    assert scales["PLC-2 chlorine_mg_l"] == pytest.approx(expected_p90)
    assert scales["PLC-2 chlorine_mg_l"] > expected_p50 + 0.1 and scales["PLC-2 chlorine_mg_l"] < 1.0

    one_run = Snapshot(snap.table.slice(0, 6), [], {"split": "one"})
    with pytest.raises(ValueError, match="at least 2"):
        m3_train.oof_signals(one_run, sweep_marker)


def test_temperature_calibration_determinism_joblib_roundtrip_and_missing_class(tmp_path):
    snap, m2_s = _synthetic_snapshot(runs=25, windows_per_run=14, seed=4)
    trig = (snap.column("label") != m3_serving.NORMAL) | (snap.column("in_maintenance") > 0)

    art1 = m3_train.fit(snap, m2_s, SCALES, trigger_flags=trig)
    art2 = m3_train.fit(snap, m2_s, SCALES, trigger_flags=trig)
    assert art1["temperature"] is not None and 0.25 <= art1["temperature"] <= 10.0
    assert art1["operator_ranges"] == RANGES and "safe_bands" not in art1

    path = tmp_path / "m3.joblib"
    joblib.dump(art1, path, compress=3)
    reloaded = load(path)

    p1 = m3_serving.predict_proba(art1, snap.table, m2_scores=m2_s)
    p2 = m3_serving.predict_proba(art2, snap.table, m2_scores=m2_s)
    p_disk = m3_serving.predict_proba(reloaded, snap.table, m2_scores=m2_s)
    assert np.array_equal(p1, p2) and np.array_equal(p1, p_disk)
    assert p1.shape == (snap.table.num_rows, len(m3_serving.CLASSES))
    assert np.all(np.isfinite(p1)) and np.all(p1 >= 0.0) and np.allclose(p1.sum(axis=1), 1.0, atol=1e-6)

    # The ranges come from the artifact, not from the live registers
    wide = {**art1, "operator_ranges": {**RANGES, "dosing_rate_sp": (0, 200)}}
    assert not np.array_equal(m3_serving.predict_proba(wide, snap.table, m2_scores=m2_s), p1)

    # Temperature scaling must soften/sharpen probabilities while strictly preserving argmax
    hot = {**art1, "temperature": 4.0}
    cold = {**art1, "temperature": 0.5}
    p_hot = m3_serving.predict_proba(hot, snap.table, m2_scores=m2_s)
    p_cold = m3_serving.predict_proba(cold, snap.table, m2_scores=m2_s)
    assert np.array_equal(p_hot.argmax(axis=1), p_cold.argmax(axis=1))
    assert p_cold.max(axis=1).mean() > p_hot.max(axis=1).mean()

    # Non-positive temperature must be rejected
    for bad_t in (0.0, -1.0):
        with pytest.raises(ValueError, match="temperature must be positive"):
            m3_serving.predict_proba({**art1, "temperature": bad_t}, snap.table.slice(0, 6), m2_scores=m2_s[:6])

    # Missing class in training must stay strictly 0.0 even under temperature scaling (T = 3.5)
    starts = snap.column("window_start")
    no_flood_mask = ~np.isin(starts, starts[snap.column("label") == FLOOD])  # whole windows
    sub_snap = Snapshot(snap.table.filter(pa.array(no_flood_mask)), [], snap.manifest)
    art_sub = m3_train.fit(sub_snap, m2_s[no_flood_mask], SCALES)
    art_sub["temperature"] = 3.5
    p_sub = m3_serving.predict_proba(art_sub, snap.table.slice(0, 6), m2_scores=m2_s[:6])
    assert p_sub.shape == (6, len(m3_serving.CLASSES))
    assert np.all(p_sub[:, m3_train.CLASS_INDEX[AttackType.COMMAND_FLOOD.value]] == 0.0)
    assert np.allclose(p_sub.sum(axis=1), 1.0, atol=1e-6)


def test_a_flood_is_a_flood_with_any_function_code_at_any_plc_and_in_any_state():
    snap, m2_s = _synthetic_snapshot(seed=1)
    assert not snap.column("writes_multiple").any() and not snap.column("unknown_source_commands").any()
    art = m3_train.fit(snap, m2_s, SCALES)  # learns floods with code 6 at PLC-3 only
    rows = slice(0, 9)  # 3 windows of all PLCs
    for state in ({}, {"pump_on_last": 0, "pump_on_mean": 0}, {"in_maintenance": 1},
                  {"safe_mode": 1, "safe_mode_any": 1}):
        flood = everywhere(snap.table.slice(0, 9), unplanned_writes=250, write_gap_min_s=0.02, **state)
        single, multiple = (m3_serving.predict_proba(
            art, everywhere(flood, **{"writes_single": 0, "writes_multiple": 0, code: 250}), m2_s[rows])
            for code in ("writes_single", "writes_multiple"))
        assert np.array_equal(single, multiple), state
        assert set(multiple.argmax(axis=1)) == {m3_train.CLASS_INDEX[FLOOD]}, state


def test_generalization_plc3_spoofing_known_source_and_shuffled_labels():
    snap_tr, m2_tr = _synthetic_snapshot(runs=25, windows_per_run=14, seed=1)
    art = m3_train.fit(snap_tr, m2_tr, SCALES)

    snap_te, m2_te = _synthetic_snapshot(runs=3, windows_per_run=14, seed=2)
    plc_col = snap_te.column("plc_id")
    plc3_normal = np.flatnonzero((plc_col == "PLC-3") & (snap_te.column("label") == m3_serving.NORMAL))
    in_window = snap_te.column("window_start") - snap_te.column("window_start").min()
    spoof_row, lost_write = (plc3_normal[in_window[plc3_normal] == w * np.timedelta64(30, "s")][0] for w in (9, 4))
    # 19x scale -> capped at 12.0. A setpoint changed in window 9 and none before 4, so only one is an attack.
    m2_te[[spoof_row, lost_write], PRESSURE] = 0.19

    preds = m3_serving.predict(art, snap_te.table, m2_scores=m2_te)
    assert preds[spoof_row] == AttackType.SENSOR_SPOOFING.value
    # Normal PLC-3 rows must NOT be predicted as spoofing
    assert np.all(preds[np.setdiff1d(plc3_normal, spoof_row)] == m3_serving.NORMAL)
    # Compromised-HMI scan, flood, and malicious setpoint all classified correctly
    y_te = snap_te.column("label")
    assert preds[np.flatnonzero(y_te == AttackType.RECONNAISSANCE.value)[0]] == AttackType.RECONNAISSANCE.value
    assert preds[np.flatnonzero(y_te == AttackType.COMMAND_FLOOD.value)[0]] == AttackType.COMMAND_FLOOD.value
    assert preds[np.flatnonzero(y_te == AttackType.MALICIOUS_SETPOINT.value)[0]] == AttackType.MALICIOUS_SETPOINT.value

    # Wrong-implementation guard: shuffled labels must collapse macro F1 near majority-class baseline
    rng = np.random.default_rng(7)
    shuffled_labels = rng.permutation(snap_tr.column("label"))
    idx = snap_tr.table.schema.get_field_index("label")
    shuf_table = snap_tr.table.set_column(idx, "label", pa.array(shuffled_labels))
    art_shuf = m3_train.fit(Snapshot(shuf_table, [], snap_tr.manifest), m2_tr, SCALES)
    shuf_preds = m3_serving.predict(art_shuf, snap_te.table, m2_scores=m2_te)
    shuf_mf1 = f1_score(y_te, shuf_preds, labels=list(m3_serving.CLASSES), average="macro", zero_division=0)
    real_mf1 = f1_score(y_te, preds, labels=list(m3_serving.CLASSES), average="macro", zero_division=0)
    assert real_mf1 > 0.85 and shuf_mf1 < 0.35


def test_evaluate_split_importances_draw_confusion_and_latency(tmp_path, monkeypatch):
    snap, m2_s = _synthetic_snapshot(runs=25, windows_per_run=14, seed=5)
    trig = (snap.column("label") != m3_serving.NORMAL) | (snap.column("in_maintenance") > 0)
    art = m3_train.fit(snap, m2_s, SCALES, trigger_flags=trig)

    # evaluate_split on synthetic run with known attacks
    ev = m3_train.evaluate_split(art, snap, m2_s, trig)
    assert ev["macro_f1"] > 0.90
    assert ev["events"]["total"] == len(snap.attacks)
    assert ev["events"]["correct"] == ev["events"]["triggered"] == len(snap.attacks)
    assert "PLC-2" in ev["spoofing_by_plc"]["windows"]

    # Permutation feature importance returns all features with positive signal on key features
    imps = m3_train.compute_importances(art, snap, m2_s)
    assert set(imps) == set(m3_serving.FEATURES)
    assert max(imps.values()) > 0.05

    # Confusion matrix PNG renders when matplotlib is installed, and returns False cleanly when absent (e.g. CI)
    chart = tmp_path / "cm.png"
    drawn = m3_train.draw_confusion(ev["confusion_matrix"], chart)
    if importlib.util.find_spec("matplotlib") is not None:
        assert drawn is True and chart.exists() and chart.stat().st_size > 1000
    else:
        assert drawn is False and not chart.exists()

    # Latency check: M3 + M1 + M2 < 100 ms per 3-PLC window (both median and max)
    m1_art = m1_train.fit(snap)
    m2_art = m2_train.fit({"train": snap, "sweep": snap})
    rows = []
    monkeypatch.setattr(m3_train, "predict_proba", lambda art, table, **kw: rows.append(table.num_rows)
                        or m3_serving.predict_proba(art, table, **kw))
    lat = m3_train.scoring_time_ms(art, m1_art, m2_art, snap, windows=20)  # with pump switches and safe mode
    assert rows == [41 * 3] * 20  # what serving needs for the newest window
    assert lat["m3_only"]["median"] < 100.0 and lat["m3_only"]["max"] < 100.0
    assert lat["m1_m2_m3"]["median"] < 100.0 and lat["m1_m2_m3"]["max"] < 100.0


def test_cli_secrets_and_failed_run_preserves_old_results(tmp_path, monkeypatch, capsys):
    secret = "super-secret-pw-123"
    # 1. Embedded password in URI rejected before MLflow call
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"http://user:{secret}@localhost:5001")
    with pytest.raises(SystemExit) as exit_info:
        m3_train.main([])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and secret not in err and err.count("\n") == 1

    # 2. Failed MLflow call never leaks MLFLOW_TRACKING_PASSWORD and leaves existing results intact
    from mlflow.exceptions import MlflowException

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", secret)
    out_dir = tmp_path / "m3_out"
    out_dir.mkdir()
    sentinel = out_dir / "README.md"
    sentinel.write_text("previous results", encoding="utf-8")
    monkeypatch.setattr(m3_train, "OUT", out_dir)
    monkeypatch.setattr("mlflow.set_experiment", lambda _: (_ for _ in ()).throw(MlflowException(f"failed at {secret}")))
    with pytest.raises(SystemExit) as exit_info2:
        m3_train.main([])
    err2 = capsys.readouterr().err
    assert exit_info2.value.code == 2 and secret not in err2 and err2.count("\n") == 1
    assert sentinel.read_text(encoding="utf-8") == "previous results"


# Rules, alarms and the other measures of evaluation/m3.py

def restoring(seconds: float, *args, **kwargs) -> AttackRecord:
    """record() of an attack that puts the setpoint back after this time."""
    return record(*args, **kwargs).model_copy(update={"parameters": {"restored_after_s": seconds}})


def test_the_rules_compare_with_the_attack_free_training_windows():
    attacks = [record(910, 1000)]  # PLC-2, windows 30 to 33, and not attack-free until window 43
    train = plant(60, attacks=attacks, writes_single={("PLC-1", 1): 2, ("PLC-2", 31): 50, ("PLC-2", 43): 9},
                  writes_multiple={("PLC-1", 1): 1}, registers={("PLC-1", 5): 4, ("PLC-2", 40): 30})
    snap = plant(10, writes_single={("PLC-1", 0): 3, ("PLC-1", 1): 2, ("PLC-1", 2): 4, ("PLC-1", 3): 4},
                 writes_multiple={("PLC-1", 1): 2}, registers={("PLC-1", 2): 5, ("PLC-1", 4): 4, ("PLC-1", 5): 5},
                 sp_level_stop_sp={("PLC-1", i): 379 for i in (3, 5, 6, 7)})
    m2_flags = flags(snap, *(("run", "PLC-1", i) for i in (2, 5, 6, 8)))
    assert rules(train, snap, m2_flags)[:10].tolist() == [
        NORMAL, FLOOD, FLOOD, FLOOD, NORMAL, SCAN, SETPOINT, SETPOINT, SPOOFING, NORMAL]
    assert (rules(train, snap, m2_flags)[10:] == NORMAL).all()


def test_the_second_form_of_the_rules_needs_a_recent_setpoint_change():
    train = plant(5, attacks=[restoring(590.0, 0, 60, SPOOFING, number=1), restoring(610.0, 0, 60, SPOOFING, number=2),
                              restoring(5000.0, 0, 60, SETPOINT, number=3)])
    assert longest_hold(train) == 21  # 610 s are 20.3 windows. Only spoofing counts
    assert longest_hold(plant(5, attacks=[restoring(600.0, 0, 60, SPOOFING)])) == 20
    snap = plant(60, sp_dosing_rate_sp={("PLC-2", i): 60 for i in range(10, 60)})
    recent = changed_recently(train, snap).reshape(3, 60)
    assert np.flatnonzero(recent[1]).tolist() == list(range(10, 32))  # exactly 21 windows ago is recent
    assert not recent[[0, 2]].any()


def test_an_alarm_is_named_at_three_moments_from_its_least_normal_window_so_far():
    snap = plant(40, attacks=[record(100, 200, SPOOFING, "PLC-3", number=1),  # windows 3 to 6
                              record(210, 220, SCAN, "PLC-3", number=2)])  # window 7
    flagged = flags(snap, *(("run", "PLC-3", i) for i in (2, 4, 5, 6, 7)), ("run", "PLC-3", 30), ("run", "PLC-1", 9))
    # Window i of PLC-3 is row 80 + i. Window 3 is not flagged, so nobody is asked about it.
    p = np.tile([1.0, 0, 0, 0, 0], (120, 1))
    for row, name, value in ((83, FLOOD, 0.99), (84, SETPOINT, 0.6), (85, SPOOFING, 0.7), (87, SCAN, 0.65),
                             (110, SCAN, 0.9)):
        p[row, [0, m3_train.CLASS_INDEX[name]]] = 1 - value, value
    by_rule = np.full(120, NORMAL, dtype=object)
    by_rule[[83, 84, 85, 86, 110]] = FLOOD, SCAN, SPOOFING, SPOOFING, FLOOD
    alarms = per_alarm(snap, flagged, p, by_rule)
    assert [(a["run_id"], a["plc_id"], a["start"][11:19], a["true_class"]) for a in alarms] == [
        ("run", "PLC-1", "08:04:30", NORMAL), ("run", "PLC-3", "08:01:00", SPOOFING),
        ("run", "PLC-3", "08:15:00", NORMAL)]
    assert alarms[1]["moments"] == {  # a false alarm that turns into an attack
        "first_window": {"m3": NORMAL, "rules": NORMAL},
        "2_windows_later": {"m3": SETPOINT, "rules": SCAN},  # window 4: two of the flagged windows, not three
        "end": {"m3": SPOOFING, "rules": SPOOFING}}  # not the scan of the last window
    assert list(alarms[2]["moments"].values()) == [{"m3": SCAN, "rules": FLOOD}] * 3
    assert per_alarm(snap, np.zeros(120, bool), p, by_rule) == []


def test_missed_spoofing_windows_also_long_after_the_change():
    snap = plant(50, attacks=[
        restoring(140.0, 100, 400, SPOOFING, "PLC-2", number=1),  # windows 3 to 13, back at the start of window 8
        restoring(1000.0, 100, 1190, SPOOFING, "PLC-3", number=2),  # windows 3 to 39, back in window 36
        record(100, 400, SCAN, "PLC-1", number=3)])
    predicted = np.full(150, SPOOFING, dtype=object)
    predicted[:50] = NORMAL
    predicted[[50 + i for i in (3, 7, 8, 13, 14)]] = NORMAL
    predicted[[100 + i for i in (32, 33, 35, 36, 37)]] = NORMAL
    assert missed_spoofing(snap, predicted) == {
        "PLC-2": {"all": {"windows": 11, "missed": 4}, "late": {"windows": 0, "missed": 0}},
        "PLC-3": {"all": {"windows": 37, "missed": 5}, "late": {"windows": 3, "missed": 2}}}  # windows 33 to 35


def test_reliability_compares_the_probability_with_the_share_of_attacks():
    is_attack = np.array([False, False, True, False, True])
    groups = reliability(np.array([0, 0.1, 0.2, 0.4, 1.0]), is_attack, (0.2, 0.5, 0.8))
    assert [(g["from"], g["to"], g["number"]) for g in groups] == [
        (0, 0.2, 2), (0.2, 0.5, 2), (0.5, 0.8, 0), (0.8, 1, 1)]
    assert [g["mean_probability"] for g in groups] == [pytest.approx(0.05), pytest.approx(0.3), None, 1]
    assert [g["share_of_attacks"] for g in groups] == [0, 0.5, None, 1]


def test_m3_published_readme_matches_summary_when_present():
    readme_path = REPO / "docs" / "results" / "m3" / "README.md"
    summary_path = REPO / "docs" / "results" / "m3" / "summary.json"
    chart_path = REPO / "docs" / "results" / "m3" / "confusion-matrix.png"
    if not readme_path.exists():
        pytest.skip("docs/results/m3/ not built yet")
    text = readme_path.read_text(encoding="utf-8")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "{" not in text and "| nan" not in text.lower() and "\u2014" not in text
    assert chart_path.exists() and chart_path.stat().st_size > 1000
    assert summary["temperature"] is not None and summary["temperature"] > 0
    assert set(summary["feature_importances"]) == set(m3_serving.FEATURES)
    for split in m3_train.MEASURED:
        r = summary["splits"][split]
        assert f"{r['macro_f1']:.3f}" in text
        assert f"{r['triggered']['macro_f1']:.3f}" in text
        assert f"{r['triggered']['log_loss']:.3f}" in text
        assert f"{r['events']['correct']}/{r['events']['triggered']}" in text
    for label, ab in summary["ablation"].items():
        assert label in text
        assert f"{ab['trial']['macro_f1']:.3f}" in text
