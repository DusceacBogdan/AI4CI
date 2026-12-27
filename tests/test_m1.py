"""Tests for the training of M1. MLflow writes to a temporary folder, so they need no server."""

from __future__ import annotations

import json
import sys
import time
from math import inf

import joblib
import numpy as np
import pytest

import training.m1 as m1
from common.reference import load_reference
from etl.snapshots import make_table, write_snapshot
from evaluation import baselines
from features.windows import build_rows
from simulator.run import simulate
from tests.test_attacks import FOUR, ROOT
from tests.test_evaluation import flags, snapshot
from tests.test_simulator import CONFIG, config

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning:mlflow")


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory):
    """Snapshots of one-hour runs under the names of the splits, with seeds for which M1 finds attacks."""
    folder, hmi = tmp_path_factory.mktemp("snapshots"), "10.0.1.10"
    for name, seed, source in (("train", 41, None), ("validation", 45, None), ("validation_known_source", 44, hmi)):
        attacks = [{**a, "src_ip": source} if a["type"] in ("reconnaissance", "command_flood") else a for a in FOUR]
        run = simulate(config(seed=seed, duration="1h", attacks=attacks))
        rows = build_rows(load_reference(CONFIG), [e for _, e in run.telemetry + run.modbus])
        write_snapshot(folder / name, make_table(run.run_id, rows, run.attacks), run.attacks,
                       {"split": name, "seeds": [seed], "run_ids": [run.run_id]})
    return folder


def test_the_threshold_search_stops_before_the_limit_is_first_exceeded():
    snap = snapshot()  # 30 minutes, no attack
    scores = np.zeros(180)
    for score, window in ((9, 0), (8, 20), (7, 40), (6, 10), (5, 30), (5, 50)):
        scores[flags(snap, ("run", "PLC-1", window))] = score
    # Alarms from the highest score down: 1, 2, 3, then 10 joins 0 and 20: 2, then all are one alarm: 1.
    per_day = 48  # one alarm in 30 minutes
    assert m1.find_threshold(snap, scores, 0) == inf
    assert m1.find_threshold(snap, scores, 1 * per_day) == 9
    assert m1.find_threshold(snap, scores, 2 * per_day) == 8  # not 6 or 5, although they give 2 and 1 again
    assert m1.find_threshold(snap, scores, 3 * per_day) == 0  # flags every row, one alarm per PLC


def test_the_same_training_gives_the_same_scores(snapshots, tmp_path):
    splits = baselines.load_snapshots(snapshots)
    rows = splits["validation"].table
    first, second = m1.fit(splits["train"]), m1.fit(splits["train"])
    scores = m1.score(first, rows)
    assert (scores == m1.score(second, rows)).all()
    assert splits["validation"].column("label")[scores.argmax()] != "normal"  # higher is more unusual
    assert first["model"].max_samples_ == m1.attack_free(splits["train"]).sum() > 256  # every tree sees all rows

    joblib.dump(first, tmp_path / "m1.joblib")
    loaded = m1.load(tmp_path / "m1.joblib")
    window = rows.take([0, 120, 240])  # one window of the three PLCs, as online
    assert (m1.score(loaded, window) == scores[[0, 120, 240]]).all()
    assert loaded["features"] == m1.FEATURES and loaded["sklearn_version"]
    # The order of the columns in the table does not matter, only the stored names do.
    assert (m1.score(loaded, rows.select(rows.column_names[::-1])) == scores).all()

    joblib.dump({**first, "feature_version": 0}, tmp_path / "old.joblib")
    with pytest.raises(ValueError, match="needs feature version 0"):
        m1.load(tmp_path / "old.joblib")


def test_training_uses_attack_free_rows_only(snapshots, monkeypatch):
    train, seen = baselines.load_snapshots(snapshots)["train"], []
    monkeypatch.setattr(m1.IsolationForest, "fit", lambda self, X: seen.append(X) or self)
    m1.fit(train)
    free = m1.attack_free(train)
    assert seen[0].shape == (free.sum(), len(m1.FEATURES)) and 0 < free.sum() < len(free) - 60
    assert seen[0][:, m1.FEATURES.index("registers")].max() < 10  # no scan


def test_the_commands_write_results_and_an_mlflow_run(snapshots, tmp_path, monkeypatch, capsys):
    import mlflow

    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    monkeypatch.setattr(baselines, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(m1, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(baselines, "OUT", tmp_path / "baselines")
    monkeypatch.setattr(m1, "OUT", tmp_path / "m1")
    monkeypatch.setattr(m1, "RANDOM_STATES", range(2))
    baselines.main([])
    m1.main([])
    assert m1.LIMIT == 3
    rules = json.loads((tmp_path / "baselines/summary.json").read_text())
    summary = json.loads((tmp_path / "m1/summary.json").read_text())
    any_command = baselines.ANY_COMMAND
    assert rules["static_rules"]["validation"][any_command]["detected"] == 2  # scan and flood
    assert rules["static_rules"]["validation_known_source"][any_command]["detected"] == 0
    assert summary["static_rules"]["validation"][any_command] == rules["static_rules"]["validation"][any_command]
    for split in m1.VALIDATION:  # the file gives the same result as the model it was made from
        assert summary["m1"][split] == summary["at_limits"]["3"][split]
    found = summary["m1"]["validation"]  # one hour, so a single false alarm would exceed the limit
    assert found["detected"] == 3 and found["false_alarms"] == 0
    for name in ("baselines", "m1"):
        text = (tmp_path / name / "README.md").read_text()
        assert "{" not in text and "| nan" not in text and "\u2014" not in text

    client = mlflow.MlflowClient(f"file:{tmp_path / 'mlruns'}")
    run = client.get_run(summary["mlflow_run_id"])
    assert client.get_experiment(run.info.experiment_id).name == "m1" and run.info.status == "FINISHED"
    assert run.data.params["features"] == ",".join(m1.FEATURES) and run.data.params["train_seeds"] == "[41]"
    assert run.data.metrics["validation_event_recall"] == summary["m1"]["validation"]["event_recall"]
    path = client.download_artifacts(run.info.run_id, "model/m1.joblib", str(tmp_path))
    artifact, validation = m1.load(path), baselines.load_snapshots(snapshots)["validation"]
    assert artifact["threshold"] == summary["threshold"] == m1.find_threshold(
        validation, m1.score(artifact, validation.table), m1.LIMIT) < inf
    assert summary["mlflow_run_id"] in capsys.readouterr().out


def test_only_a_logged_training_replaces_the_results(snapshots, tmp_path, monkeypatch):
    import mlflow

    monkeypatch.setattr(m1, "RANDOM_STATES", range(1))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    mlflow.set_experiment("m1")
    out, splits = tmp_path / "m1", baselines.load_snapshots(snapshots)
    out.mkdir()
    for name in ("README.md", m1.CHART):
        (out / name).write_text("old")

    def fail(*_):
        raise OSError("upload failed")

    with monkeypatch.context() as patch:
        patch.setattr(mlflow, "log_artifact", fail)
        with pytest.raises(OSError):
            m1.train(splits, out)
    assert {p.name: p.read_text() for p in out.iterdir()} == {"README.md": "old", m1.CHART: "old"}

    monkeypatch.setattr(m1, "draw", lambda *_: False)  # as without matplotlib
    run_id = m1.train(splits, out)["mlflow_run_id"]
    assert sorted(p.name for p in out.iterdir()) == ["README.md", "summary.json"]
    logged = mlflow.MlflowClient().list_artifacts(run_id, "results")
    assert sorted(f.path for f in logged) == ["results/README.md", "results/summary.json"]


def fail_with(exc, monkeypatch, capsys, uri="http://localhost:1") -> tuple[int, str]:
    """Exit code and output of the command if the training raises exc."""
    import mlflow

    def fail(*_):
        raise exc

    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(mlflow, "set_experiment", lambda name: None)
    monkeypatch.setattr(m1, "load_snapshots", lambda folder: None)
    monkeypatch.setattr(m1, "train", fail)
    with pytest.raises(SystemExit) as exit_info:
        m1.main([])
    out, err = capsys.readouterr()
    return exit_info.value.code, out + err


def test_an_mlflow_error_does_not_print_the_address(monkeypatch, capsys):
    from mlflow.exceptions import MlflowException
    from requests import HTTPError

    for error in (MlflowException, HTTPError):  # the second one if the upload of a file is refused
        code, output = fail_with(error("403 for url: http://user:hunter2@host/m1.joblib"), monkeypatch, capsys)
        assert code == 2 and "MLflow does not answer or refused" in output and output.count("\n") == 1
        assert "hunter2" not in output


def test_an_mlflow_address_with_a_password_is_refused_before_any_request(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mlflow", None)  # an import would fail
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://user:hunter2@localhost:1")
    with pytest.raises(SystemExit) as exit_info:
        m1.main([])
    out, err = capsys.readouterr()
    assert exit_info.value.code == 2 and "MLFLOW_TRACKING_PASSWORD" in err and err.count("\n") == 1
    assert "hunter2" not in out + err


def test_ctrl_c_exits_with_130(monkeypatch, capsys):
    assert fail_with(KeyboardInterrupt(), monkeypatch, capsys) == (130, "interrupted\n")


def test_an_unreachable_mlflow_is_a_one_line_error_before_training(monkeypatch, capsys):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:1")
    monkeypatch.setattr(m1, "train", lambda *_: pytest.fail("the training started"))
    begin = time.monotonic()
    with pytest.raises(SystemExit) as exit_info:
        m1.main([])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and "MLflow does not answer" in err and err.count("\n") == 1
    assert time.monotonic() - begin < 8
