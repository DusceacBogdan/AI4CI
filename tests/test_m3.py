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

from common.schemas import PLC_FOR_STAGE, STAGE_FIELDS, AttackRecord, AttackType
from etl.snapshots import Snapshot
from etl.splits import CONFIG
from features.windows import FEATURE_VERSION
from models import load
from models import m2 as m2_serving
from models import m3 as m3_serving
from simulator.config import load_config
from training import m1 as m1_train
from training import m2 as m2_train
from training import m3 as m3_train

REPO = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {"training", "evaluation", "etl", "simulator"}
SAFE_BANDS = load_config(CONFIG).safe_bands
SCALES = {"PLC-2 chlorine_mg_l": 0.005, "PLC-3 pressure_bar": 0.01}


def _synthetic_snapshot(runs: int = 25, windows_per_run: int = 14, seed: int = 0) -> tuple[Snapshot, np.ndarray]:
    """Multi-run snapshot covering pump on/off, safe mode, maintenance, lost telemetry (readings==0),
    lost writes, settling windows, and all 5 classes (spoofing on PLC-2 only, unknown_source_commands==0).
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
                sp_dose = float(55 + rng.integers(-2, 3)) if p == "PLC-2" else np.nan
                sp_flow = float(350 + rng.integers(-5, 6)) if p == "PLC-1" else np.nan
                sp_lstart = float(250 + rng.integers(-2, 3)) if p == "PLC-1" else np.nan
                sp_lstop = float(420 + rng.integers(-2, 3)) if p == "PLC-1" else np.nan
                sp_press = float(220 + rng.integers(-2, 3)) if p == "PLC-3" else np.nan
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
                rows["sp_intake_pump_mode"].append(float(rng.choice([1, 2])) if p == "PLC-1" else np.nan)
                rows["sp_dosing_pump_mode"].append(float(rng.choice([0, 1])) if p == "PLC-2" else np.nan)
                rows["sp_outflow_pump_mode"].append(float(rng.choice([1, 2])) if p == "PLC-3" else np.nan)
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
    table = pa.table({
        "plc_id": ["PLC-1", "PLC-2", "PLC-2", "PLC-3", "PLC-3"],
        "sp_dosing_rate_sp": [np.nan, 180.0, 55.0, np.nan, np.nan],
        "chlorine_mg_l_last": [np.nan, 0.45, 1.35, np.nan, np.nan],
        # PLC-1 pressure=0.5 has NO safe band; PLC-3 pressure=2.1 is inside [1.5, 3.0]; 3.5 is outside
        "pressure_bar_last": [0.5, np.nan, np.nan, 2.1, 3.5],
    })
    m2_s = np.full((5, len(m2_serving.SENSORS)), np.nan)
    cl_idx = m2_serving.SENSORS.index("PLC-2 chlorine_mg_l")
    pr_idx = m2_serving.SENSORS.index("PLC-3 pressure_bar")
    m2_s[1, cl_idx] = 0.035  # 0.035 / 0.005 = 7.0 (below cap 12)
    m2_s[2, cl_idx] = 0.200  # 0.200 / 0.005 = 40.0 -> capped at 12.0
    m2_s[3, pr_idx] = 0.050  # 0.050 / 0.010 = 5.0
    m2_s[4, pr_idx] = np.nan

    d = m3_serving.derived_features(table, m2_s, SCALES, SAFE_BANDS, operator_ranges={"dosing_rate_sp": (30, 70)}, m2_cap=12.0)
    # sp_out_of_range independent of sensor_out_of_band
    assert d["sp_out_of_range"].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]
    # sensor_out_of_band respects plc == stage_plc (PLC-1 pressure=0.5 is NOT flagged!)
    assert d["sensor_out_of_band"].tolist() == [0.0, 0.0, 1.0, 0.0, 1.0]
    # Exact division and capping (catches * vs / and missing cap!)
    assert np.isnan(d["m2_alarm_norm"][0]) and np.isnan(d["m2_alarm_norm"][4])
    assert d["m2_alarm_norm"][1] == pytest.approx(7.0)
    assert d["m2_alarm_norm"][2] == pytest.approx(12.0)
    assert d["m2_alarm_norm"][3] == pytest.approx(5.0)

    # Custom frozen operator_ranges overrides live REGISTERS
    d_wide = m3_serving.derived_features(table, m2_s, SCALES, SAFE_BANDS, operator_ranges={"dosing_rate_sp": (0, 200)})
    assert d_wide["sp_out_of_range"].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]

    # Missing required M2 / safe_bands / operator_ranges inputs must raise, not silently return zeros/NaNs
    with pytest.raises(ValueError, match="m2_scores"):
        m3_serving.matrix(table, m3_serving.FEATURES, m2_scores=None, m2_scales=SCALES, safe_bands=SAFE_BANDS, operator_ranges={"dosing_rate_sp": (30, 70)})
    with pytest.raises(ValueError, match="safe_bands"):
        m3_serving.matrix(table, m3_serving.FEATURES, m2_scores=m2_s, m2_scales=SCALES, safe_bands=None, operator_ranges={"dosing_rate_sp": (30, 70)})
    with pytest.raises(ValueError, match="operator_ranges"):
        m3_serving.matrix(table, m3_serving.FEATURES, m2_scores=m2_s, m2_scales=SCALES, safe_bands=SAFE_BANDS, operator_ranges=None)


def test_sample_weights_and_brier_multiclass():
    y = np.array([0, 0, 0, 0, 1])  # 4 normal, 1 recon -> sqrt(4/1) = 2.0
    sw = m3_train.sample_weights(y)
    assert sw.tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0, 2.0])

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

    art1 = m3_train.fit(snap, m2_s, SCALES, SAFE_BANDS, trigger_flags=trig)
    art2 = m3_train.fit(snap, m2_s, SCALES, SAFE_BANDS, trigger_flags=trig)
    assert art1["temperature"] is not None and 0.25 <= art1["temperature"] <= 10.0

    path = tmp_path / "m3.joblib"
    joblib.dump(art1, path, compress=3)
    reloaded = load(path)

    p1 = m3_serving.predict_proba(art1, snap.table, m2_scores=m2_s)
    p2 = m3_serving.predict_proba(art2, snap.table, m2_scores=m2_s)
    p_disk = m3_serving.predict_proba(reloaded, snap.table, m2_scores=m2_s)
    assert np.array_equal(p1, p2) and np.array_equal(p1, p_disk)
    assert p1.shape == (snap.table.num_rows, len(m3_serving.CLASSES))
    assert np.all(np.isfinite(p1)) and np.all(p1 >= 0.0) and np.allclose(p1.sum(axis=1), 1.0, atol=1e-6)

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
    no_flood_mask = snap.column("label") != AttackType.COMMAND_FLOOD.value
    sub_snap = Snapshot(snap.table.filter(pa.array(no_flood_mask)), [], snap.manifest)
    art_sub = m3_train.fit(sub_snap, m2_s[no_flood_mask], SCALES, SAFE_BANDS)
    art_sub["temperature"] = 3.5
    p_sub = m3_serving.predict_proba(art_sub, snap.table.slice(0, 6), m2_scores=m2_s[:6])
    assert p_sub.shape == (6, len(m3_serving.CLASSES))
    assert np.all(p_sub[:, m3_train.CLASS_INDEX[AttackType.COMMAND_FLOOD.value]] == 0.0)
    assert np.allclose(p_sub.sum(axis=1), 1.0, atol=1e-6)


def test_generalization_plc3_spoofing_known_source_and_shuffled_labels():
    snap_tr, m2_tr = _synthetic_snapshot(runs=25, windows_per_run=14, seed=1)
    art = m3_train.fit(snap_tr, m2_tr, SCALES, SAFE_BANDS)

    snap_te, m2_te = _synthetic_snapshot(runs=3, windows_per_run=14, seed=2)
    plc_col = snap_te.column("plc_id")
    plc3_normal = np.flatnonzero((plc_col == "PLC-3") & (snap_te.column("label") == m3_serving.NORMAL))
    spoof_row = plc3_normal[0]
    m2_te[spoof_row, m2_serving.SENSORS.index("PLC-3 pressure_bar")] = 0.19  # 19x scale -> capped at 12.0

    preds = m3_serving.predict(art, snap_te.table, m2_scores=m2_te)
    assert preds[spoof_row] == AttackType.SENSOR_SPOOFING.value
    # Normal PLC-3 rows must NOT be predicted as spoofing
    assert np.all(preds[plc3_normal[1:5]] == m3_serving.NORMAL)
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
    art_shuf = m3_train.fit(Snapshot(shuf_table, [], snap_tr.manifest), m2_tr, SCALES, SAFE_BANDS)
    shuf_preds = m3_serving.predict(art_shuf, snap_te.table, m2_scores=m2_te)
    shuf_mf1 = f1_score(y_te, shuf_preds, labels=list(m3_serving.CLASSES), average="macro", zero_division=0)
    real_mf1 = f1_score(y_te, preds, labels=list(m3_serving.CLASSES), average="macro", zero_division=0)
    assert real_mf1 > 0.85 and shuf_mf1 < 0.35


def test_evaluate_split_importances_draw_confusion_and_latency(tmp_path):
    snap, m2_s = _synthetic_snapshot(runs=25, windows_per_run=14, seed=5)
    trig = (snap.column("label") != m3_serving.NORMAL) | (snap.column("in_maintenance") > 0)
    art = m3_train.fit(snap, m2_s, SCALES, SAFE_BANDS, trigger_flags=trig)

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
    lat = m3_train.scoring_time_ms(art, m1_art, m2_art, snap, windows=10)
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
