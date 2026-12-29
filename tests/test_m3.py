"""Unit tests for M3 (attack classifier) and serving isolation of models/m1.py and models/m3.py."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pytest

from common.schemas import PLC_FOR_STAGE, AttackType
from etl.snapshots import Snapshot
from etl.splits import CONFIG
from features.windows import FEATURE_VERSION
from models import load
from models import m1 as m1_serving
from models import m2 as m2_serving
from models import m3 as m3_serving
from simulator.config import load_config
from training import m3 as m3_train

REPO = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {"training", "evaluation", "etl", "simulator"}


def _synthetic_snapshot(runs: int = 4, windows_per_run: int = 12, seed: int = 0) -> tuple[Snapshot, np.ndarray]:
    """Small multi-run snapshot covering pump on/off, safe mode, maintenance, lost telemetry, and all 5 classes."""
    rng = np.random.default_rng(seed)
    plcs = sorted(PLC_FOR_STAGE.values())
    rows = {
        "run_id": [], "plc_id": [], "window_start": [], "label": [], "attack_id": [],
        "reads": [], "writes_single": [], "writes_multiple": [], "exceptions": [],
        "sources": [], "unknown_source_commands": [], "registers": [], "new_source_registers": [],
        "write_gap_min_s": [], "unplanned_writes": [], "in_maintenance": [],
        "safe_mode": [], "safe_mode_any": [],
        "sp_dosing_rate_sp": [], "chlorine_mg_l_last": [], "pressure_bar_last": [],
    }
    m2_scores = []
    for r in range(runs):
        run_id = f"run-{r}"
        for w in range(windows_per_run):
            for p in plcs:
                label = m3_serving.NORMAL
                reads, ws, wm, exc, regs, nsr, wgap, unw = 15, 0, 0, 0, 1, 0, 3600.0, 0
                maint = int(w == 1)
                safe = int(w == 2)
                sp_dose = 55.0 if p == "PLC-2" else np.nan
                cl_last = 0.45 if p == "PLC-2" else np.nan
                pr_last = 2.1 if p == "PLC-3" else np.nan
                m2_row = [np.nan] * len(m2_serving.SENSORS)
                if p == "PLC-2":
                    m2_row[m2_serving.SENSORS.index("PLC-2 chlorine_mg_l")] = float(rng.uniform(0.001, 0.004))
                elif p == "PLC-3":
                    m2_row[m2_serving.SENSORS.index("PLC-3 pressure_bar")] = float(rng.uniform(0.002, 0.008))

                # Lost telemetry window (NaN M2 score, NaN sensor)
                if w == 3:
                    cl_last, pr_last = np.nan, np.nan
                    m2_row = [np.nan] * len(m2_serving.SENSORS)
                elif w == 5 and p == "PLC-1":
                    label = AttackType.RECONNAISSANCE.value
                    reads, regs, nsr = 300, 50, 50
                elif w == 6 and p == "PLC-2":
                    label = AttackType.MALICIOUS_SETPOINT.value
                    sp_dose, cl_last = 180.0, 1.35
                elif w == 7 and p == "PLC-2":
                    label = AttackType.SENSOR_SPOOFING.value
                    m2_row[m2_serving.SENSORS.index("PLC-2 chlorine_mg_l")] = 0.035
                elif w == 8 and p == "PLC-3":
                    label = AttackType.COMMAND_FLOOD.value
                    ws, unw, wgap = 250, 250, 0.02

                rows["run_id"].append(run_id)
                rows["plc_id"].append(p)
                rows["window_start"].append(np.datetime64("2026-12-01T08:00:00") + np.timedelta64(30 * w, "s"))
                rows["label"].append(label)
                rows["attack_id"].append(None if label == m3_serving.NORMAL else f"{run_id}-{label}")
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
                rows["sp_dosing_rate_sp"].append(sp_dose)
                rows["chlorine_mg_l_last"].append(cl_last)
                rows["pressure_bar_last"].append(pr_last)
                m2_scores.append(m2_row)
    return Snapshot(pa.table(rows), [], {"split": "synthetic"}), np.asarray(m2_scores, dtype=float)


@pytest.mark.parametrize("path", [REPO / "models" / "m1.py", REPO / "models" / "m3.py"])
def test_serving_modules_do_not_import_offline_packages(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not (imported & FORBIDDEN_IMPORTS), f"{path.name} imports forbidden packages: {imported & FORBIDDEN_IMPORTS}"


def test_no_label_columns_in_m3_features():
    assert "label" not in m3_serving.FEATURES
    assert "attack_id" not in m3_serving.FEATURES
    assert "unknown_source_commands" not in m3_serving.FEATURES
    assert "plc_id" not in m3_serving.FEATURES


def test_models_load_rejects_wrong_feature_version(tmp_path):
    path = tmp_path / "m3.joblib"
    joblib.dump({"feature_version": FEATURE_VERSION + 1}, path)
    with pytest.raises(ValueError, match="feature version"):
        load(path)


def test_determinism_probability_contract_and_plant_states():
    snap, m2_s = _synthetic_snapshot(runs=4, windows_per_run=12, seed=0)
    scales = {"PLC-2 chlorine_mg_l": 0.005, "PLC-3 pressure_bar": 0.01}
    safe_bands = load_config(CONFIG).safe_bands

    art1 = m3_train.fit(snap, m2_s, scales, safe_bands)
    art2 = m3_train.fit(snap, m2_s, scales, safe_bands)
    p1 = m3_serving.predict_proba(art1, snap.table, m2_scores=m2_s)
    p2 = m3_serving.predict_proba(art2, snap.table, m2_scores=m2_s)

    assert np.array_equal(p1, p2)
    assert p1.shape == (snap.table.num_rows, len(m3_serving.CLASSES))
    assert np.all(np.isfinite(p1)) and np.all(p1 >= 0.0)
    assert np.allclose(p1.sum(axis=1), 1.0, atol=1e-6)
    assert list(art1["classes"]) == list(m3_serving.CLASSES)


def test_generalizes_to_unseen_plc3_spoofing_and_known_source_attacks():
    # Train has spoofing on PLC-2 ONLY and unknown_source_commands == 0 everywhere (>= 25 rows/class > min_samples_leaf)
    snap_tr, m2_tr = _synthetic_snapshot(runs=25, windows_per_run=12, seed=1)
    scales = {"PLC-2 chlorine_mg_l": 0.005, "PLC-3 pressure_bar": 0.01}
    safe_bands = load_config(CONFIG).safe_bands
    art = m3_train.fit(snap_tr, m2_tr, scales, safe_bands)

    # Test row: unseen PLC-3 spoofing with huge normalized residual (19x scale -> capped at 8.0)
    snap_te, m2_te = _synthetic_snapshot(runs=2, windows_per_run=12, seed=2)
    plc_col = snap_te.column("plc_id")
    plc3_rows = np.flatnonzero(plc_col == "PLC-3")
    spoof_row = plc3_rows[4]  # normal window on PLC-3
    m2_te[spoof_row, m2_serving.SENSORS.index("PLC-3 pressure_bar")] = 0.19  # 19x scale

    preds = m3_serving.predict(art, snap_te.table, m2_scores=m2_te)
    assert preds[spoof_row] == AttackType.SENSOR_SPOOFING.value
    # Compromised-HMI scan and flood (unknown_source_commands == 0) must still be classified
    y_te = snap_te.column("label")
    assert preds[np.flatnonzero(y_te == AttackType.RECONNAISSANCE.value)[0]] == AttackType.RECONNAISSANCE.value
    assert preds[np.flatnonzero(y_te == AttackType.COMMAND_FLOOD.value)[0]] == AttackType.COMMAND_FLOOD.value
    assert preds[np.flatnonzero(y_te == AttackType.MALICIOUS_SETPOINT.value)[0]] == AttackType.MALICIOUS_SETPOINT.value


def test_oof_signals_never_fits_on_scored_run_id(monkeypatch):
    snap, _ = _synthetic_snapshot(runs=4, windows_per_run=6, seed=3)
    seen_pairs = []

    def fake_m1_fit(tr_snap):
        return {"tr_runs": set(tr_snap.column("run_id"))}

    def fake_m1_score(art, table):
        va_runs = set(table["run_id"].to_numpy())
        assert not (art["tr_runs"] & va_runs), "in-sample leakage detected!"
        seen_pairs.append((art["tr_runs"], va_runs))
        return np.zeros(table.num_rows)

    def fake_m2_fit(snaps):
        return {"tr_runs": set(snaps["train"].column("run_id"))}

    def fake_m2_score(art, table):
        va_runs = set(table["run_id"].to_numpy())
        assert not (art["tr_runs"] & va_runs), "in-sample leakage detected!"
        return np.full((table.num_rows, len(m2_serving.SENSORS)), 0.01)

    monkeypatch.setattr(m3_train.m1_train, "fit", fake_m1_fit)
    monkeypatch.setattr(m3_train, "m1_score", fake_m1_score)
    monkeypatch.setattr(m3_train.m2_train, "fit", fake_m2_fit)
    monkeypatch.setattr(m3_train, "m2_score", fake_m2_score)

    oof_m1, oof_m2, scales = m3_train.oof_signals(snap, snap, n_splits=4)
    assert len(seen_pairs) == 4
    assert not np.isnan(oof_m1).any()
    assert all(v > 0 for v in scales.values())


def test_cli_rejects_password_in_mlflow_uri_without_printing_it(monkeypatch, capsys):
    secret = "super-secret-pw-123"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"http://user:{secret}@localhost:5001")
    with pytest.raises(SystemExit) as exit_info:
        m3_train.main([])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2
    assert secret not in err
    assert err.count("\n") == 1


def test_m3_published_readme_matches_summary_when_present():
    readme_path = REPO / "docs" / "results" / "m3" / "README.md"
    summary_path = REPO / "docs" / "results" / "m3" / "summary.json"
    if not readme_path.exists():
        pytest.skip("docs/results/m3/ not built yet")
    text = readme_path.read_text(encoding="utf-8")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "{" not in text and "| nan" not in text.lower() and "\u2014" not in text
    assert f"{summary['splits']['trial']['macro_f1']:.3f}" in text
