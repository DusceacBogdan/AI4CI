"""Tests of the model registry and the model server, with small models. The check numbers are those of the brief."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from threading import Event, Thread

import joblib
import mlflow
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository
from requests import HTTPError

import models.__main__ as command
import training.registry as commands
from common.schemas import AttackType
from evaluation.model_server import body, compare
from features.windows import FEATURE_VERSION
from models import EMPTY, m1, m2, m3, registry
from models.registry import NAMES, Champions, aliases, champions
from models import server as serving
from models.server import create_app
from tests.test_attacks import skip_or_fail
from tests.test_m2 import few_trees, snapshots, splits  # noqa: F401  (fixtures)
from training import m1 as m1_train
from training import m2 as m2_train
from training import m3 as m3_train

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning:mlflow", "ignore::FutureWarning:mlflow")
REPO = Path(__file__).resolve().parents[1]
PLCS = m2.PLCS
SECRET = "hunter2"
GOOD = {  # metrics of a run, for all three models
    "validation_detected": 10, "validation_known_source_detected": 10, "validation_false_alarms": 5,
    "validation_known_source_false_alarms": 5, "validation_recall_sensor_spoofing": 0.8, "validation_macro_f1": 0.9}


@pytest.fixture(scope="module")
def small(splits):  # noqa: F811
    """Models that were trained on two hours, with thresholds."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(m2_train.PARAMETERS, "max_iter", 10)
        patch.setitem(m3_train.PARAMETERS, "max_iter", 10)
        one, two = {**m1_train.fit(splits["train"]), "threshold": 0.6}, m2_train.fit(splits)
        two["thresholds"] = {sensor: 0.05 for sensor in m2.ALARM_SENSORS}
        three = m3_train.fit(splits["train"], m2.score(two, splits["train"].table), dict.fromkeys(m2.ALARM_SENSORS, 0.01))
    return {"m1": one, "m2": two, "m3": {**three, "temperature": 2.0}}


@pytest.fixture
def client(tmp_path, monkeypatch) -> MlflowClient:
    """An empty MLflow in a folder."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    mlflow.set_tracking_uri(f"file:{tmp_path / 'mlruns'}")
    yield MlflowClient()
    mlflow.set_tracking_uri(None)


def log(name: str, artifact, folder: Path, experiment="models", seeds=(21, 22), **metrics) -> str:
    """The id of a finished training run with this model file."""
    path = folder / f"{name}.joblib"
    if isinstance(artifact, bytes):
        path.write_bytes(artifact)
    else:
        joblib.dump(artifact, path)
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        mlflow.log_param("validation_seeds", str(seeds))
        mlflow.log_metrics({**GOOD, **metrics})
        mlflow.log_artifact(str(path), "model")
    return run.info.run_id


def crown(client, name: str, run_id: str, alias="champion") -> None:
    """Make the run the champion, also if register() would refuse it."""
    try:
        client.create_registered_model(name)
    except MlflowException:
        pass
    version = client.create_model_version(name, f"runs:/{run_id}/model", run_id, await_creation_for=0).version
    client.set_registered_model_alias(name, alias, version)


@pytest.fixture
def server(client, small, tmp_path) -> TestClient:
    for name in NAMES:
        crown(client, name, log(name, small[name], tmp_path))
    return TestClient(create_app(client))


def windows_of(table: pa.Table) -> list[list[dict]]:
    """The rows of each window of a table with one run."""
    rows = table.sort_by([("window_start", "ascending"), ("plc_id", "ascending")]).to_pylist()
    return [rows[i:i + len(PLCS)] for i in range(0, len(rows), len(PLCS))]


def first_run(snapshot) -> pa.Table:
    return snapshot.table.filter(pc.equal(snapshot.table["run_id"], snapshot.table["run_id"][0]))


def ask(server, endpoint: str, windows, from_run_start=False, **changes):
    return server.post(f"/{endpoint}", json={**body(windows, from_run_start), **changes})


# Check 1

def test_the_answers_are_those_of_direct_calls_in_every_state(server, small, splits):  # noqa: F811
    seen = set()
    for split in ("train", "validation_known_source", "trial", "sweep"):
        windows = windows_of(first_run(splits[split]))
        lost = {name: None for name in EMPTY["PLC-2"] if EMPTY["PLC-2"][name] is None}
        windows[60] = [{**row, **(lost if row["plc_id"] == "PLC-2" else {})} for row in windows[60]]
        for i in (*range(5), *range(5, len(windows), 3), 60, 61):
            latest = windows[max(0, i - 40):i + 1]
            table = pa.Table.from_pylist([row for window in latest for row in window], splits[split].table.schema)
            one, two = m1.score(small["m1"], table)[-3:], m2.score(small["m2"], table)
            three = m3.predict_proba(small["m3"], table, two)[-3:]

            answer = ask(server, "score", latest, i < 40).json()
            assert answer["m1_scores"] == dict(zip(PLCS, one))
            for column, (sensor, (plc, _)) in enumerate(m2.SENSOR_COLUMNS.items()):
                want = two[-3:][PLCS.index(plc), column]
                assert answer["m2_residuals"][sensor] == (None if np.isnan(want) else want)
            assert answer["thresholds"] == {"m1": 0.6, "m2": small["m2"]["thresholds"]}
            assert answer["window_start"] == latest[-1][0]["window_start"].isoformat().replace("+00:00", "Z")
            answer = ask(server, "classify", latest, i < 40).json()
            assert answer["probabilities"] == {plc: dict(zip(m3.CLASSES, p)) for plc, p in zip(PLCS, three.tolist())}

            seen |= {("pump", row["pump_on_last"]) for row in latest[-1] if row["plc_id"] == "PLC-1"}
            seen |= {(name, row[name]) for row in latest[-1] for name in ("safe_mode", "in_maintenance", "label")}
            seen |= {("lost", row["readings"] == 0 or row["chlorine_mg_l_mean"] is None)
                     for row in latest[-1] if row["plc_id"] == "PLC-2"}
    assert {("pump", 0), ("pump", 1), ("safe_mode", 1), ("in_maintenance", 1), ("lost", True)} <= seen
    assert {("label", kind.value) for kind in AttackType} <= seen


# Check 2, on the short runs. evaluation.model_server does it on the real snapshot.

def test_the_latest_windows_are_enough_and_the_comparison_finds_a_difference(server, small, splits, monkeypatch):  # noqa: F811
    monkeypatch.setattr("evaluation.model_server.requests.Session", lambda: server)
    monkeypatch.setattr(server, "post", lambda url, json, timeout: TestClient.post(server, url, json=json))
    models = Champions(dict.fromkeys(NAMES, 1), small)
    result = compare("", models, splits["validation"].table)
    assert result["largest_difference"] <= 1e-9 and result["windows"] > 60 and result["attack"] and result["start"] == 41
    with pytest.raises(ValueError, match="other versions"):
        compare("", models._replace(versions=dict.fromkeys(NAMES, 2)), splits["validation"].table)
    other = {**small["m3"], "temperature": small["m3"]["temperature"] * 2}
    with pytest.raises(ValueError, match="/classify differs"):
        compare("", models._replace(artifacts={**small, "m3": other}), splits["validation"].table)


# Check 3

@pytest.mark.parametrize("last", [45, 110])
def test_too_few_windows_need_the_word_of_the_caller(server, splits, last):  # noqa: F811
    windows = windows_of(first_run(splits["train"]))
    for endpoint, needed in (("score", 5), ("classify", 41)):
        latest = windows[last - needed + 1:last + 1]
        assert ask(server, endpoint, latest).status_code == 200
        for few in (latest[1:], latest[-1:]):
            refused = ask(server, endpoint, few)
            assert refused.status_code == 422 and f"the last {needed} windows" in refused.json()["detail"]
            assert ask(server, endpoint, few, True).status_code == 200
    young = ask(server, "score", windows[:4], True).json()
    assert set(young["m2_residuals"].values()) == {None} and None not in young["m1_scores"].values()
    grown = ask(server, "score", windows[:5], True).json()
    assert None not in grown["m2_residuals"].values()


# Check 4

def changed(windows, plc="PLC-2", window=-1, **features) -> list[list[dict]]:
    windows = [[dict(row) for row in rows] for rows in windows]
    next(row for row in windows[window] if row["plc_id"] == plc).update(features)
    return windows


def test_bad_rows_are_refused_with_one_line(server, splits):  # noqa: F811
    windows = windows_of(first_run(splits["sweep"]))[:41]
    good = body(windows[-5:], True)  # so that no row is missing for either endpoint

    def without(rows, name):
        return [{**row, "features": {k: v for k, v in row["features"].items() if k != name}} for row in rows]

    def label(rows):
        return [*rows[:-1], {**rows[-1], "features": {**rows[-1]["features"], "label": 1}}]

    bad = {
        "feature version": {**good, "feature_version": FEATURE_VERSION + 1},
        "Field required": {"rows": good["rows"]},
        "one row of each PLC": {**good, "rows": good["rows"][:-1]},
        "every window needs one row": {**good, "rows": [*good["rows"], good["rows"][0]]},
        "needs one row of each": {**good, "rows": [*good["rows"][:-1], {**good["rows"][-1], "plc_id": "PLC-9"}]},
        "no window follows": body([*windows[:2], *windows[3:6]], True),
        "missing or unknown features: chlorine_mg_l_mean": {**good, "rows": without(good["rows"], "chlorine_mg_l_mean")},
        "missing or unknown features: label": {**good, "rows": label(good["rows"])},
        "no value for reads": body(changed(windows[-5:], reads=None), True),
        "no value for sp_dosing_rate_sp": body(changed(windows[-5:], window=0, sp_dosing_rate_sp=None), True),
        "Extra inputs": {**good, "path": "/tmp/m1.joblib"},
        "at least 1 item": {**good, "rows": []},
        "at most 123 items": body([*windows, *windows[:1]], False),
        "timezone": {**good, "rows": [{**row, "window_start": row["window_start"][:19]} for row in good["rows"]]},
    }
    for endpoint in ("score", "classify"):
        for reason, request in bad.items():
            answer = server.post(f"/{endpoint}", json=request)
            assert answer.status_code == 422 and reason in answer.json()["detail"], (reason, answer.text)
            assert "\n" not in answer.json()["detail"] and len(answer.text) < 400
        for name in ("two\nlines", "\ud800", "x" * 100_000):  # an answer quotes the name
            features = {**good["rows"][0]["features"], name: 1}
            for request in ({**good, name: 1}, {**good, "rows": [{**good["rows"][0], "features": features}]
                                                + good["rows"][1:]}):
                answer = server.post(f"/{endpoint}", content=json.dumps(request),
                                     headers={"Content-Type": "application/json"})
                assert answer.status_code == 422 and "\n" not in answer.json()["detail"] and len(answer.text) < 400
        for start in ("0001-01-01T00:00:00+14:00", "9999-12-31T23:59:30-14:00"):
            answer = server.post(f"/{endpoint}", json={**good, "rows": [
                {**row, "window_start": start} for row in good["rows"][:3]]})
            assert answer.status_code == 422 and "window_start" in answer.json()["detail"]
        for value in ("NaN", "Infinity", "-Infinity"):
            text = json.dumps(good).replace('"reads": ', f'"reads": {value}, "x": ', 1)
            answer = server.post(f"/{endpoint}", content=text, headers={"Content-Type": "application/json"})
            assert answer.status_code == 422 and "finite" in answer.json()["detail"]


def test_the_order_of_the_rows_does_not_matter_and_lost_readings_are_fine(server, splits):  # noqa: F811
    windows = windows_of(first_run(splits["sweep"]))
    last = max(i for i, window in enumerate(windows) if any(row["safe_mode"] for row in window))
    windows = windows[last - 40:last + 1]
    for endpoint in ("score", "classify"):
        request = body(windows, False)
        assert server.post(f"/{endpoint}", json={**request, "rows": request["rows"][::-1]}).json() == server.post(
            f"/{endpoint}", json=request).json()
        lost = ask(server, endpoint, changed(windows, chlorine_mg_l_mean=None))
        assert lost.status_code == 200
    residuals = ask(server, "score", changed(windows, chlorine_mg_l_mean=None)).json()["m2_residuals"]
    assert residuals["PLC-2 chlorine_mg_l"] is None and residuals["PLC-3 pressure_bar"] is not None


# Checks 5 and 6

@pytest.fixture(scope="module")
def others(small, splits):  # noqa: F811
    """Other models, in which everything that an answer shows is different."""
    return {"m1": {**m1_train.fit(splits["train"], random_state=1), "threshold": float("inf")},
            "m2": {**m2_train.fit(splits, 1), "thresholds": dict.fromkeys(m2.ALARM_SENSORS, 0.07)},
            "m3": {**small["m3"], "temperature": 4.0}}


@pytest.mark.parametrize("endpoint, module, step", [
    ("score", serving, "to_table"), ("score", m1, "score"), ("score", m2, "score"),
    ("classify", serving, "to_table"), ("classify", m2, "score"), ("classify", m3, "predict_proba")])
def test_a_reload_serves_the_new_champions_and_never_mixes(
        server, client, others, splits, tmp_path, monkeypatch, endpoint, module, step):  # noqa: F811
    windows, names = windows_of(first_run(splits["train"]))[:41], {"score": ("m1", "m2"), "classify": ("m2", "m3")}
    before = ask(server, endpoint, windows).json()
    assert before["model_versions"] == dict.fromkeys(names[endpoint], 1)
    for name in NAMES:
        crown(client, name, log(name, others[name], tmp_path))
    assert ask(server, endpoint, windows).json() == before  # nothing changes without a reload

    original = getattr(module, step)

    def reload_first(*args):
        monkeypatch.setattr(module, step, original)
        assert server.post("/reload").json() == {"model_versions": dict.fromkeys(NAMES, 2)}
        return original(*args)

    monkeypatch.setattr(module, step, reload_first)
    assert ask(server, endpoint, windows).json() == before
    after = ask(server, endpoint, windows).json()
    assert after["model_versions"] == dict.fromkeys(names[endpoint], 2)
    assert all(after[key] != before[key] for key in set(after) - {"window_start"})
    assert endpoint == "classify" or after["thresholds"]["m1"] is None  # it is infinite


def test_a_slow_reload_does_not_bring_older_models_back(server, small, monkeypatch):
    begun, other_done, calls = Event(), Event(), []

    def load(_):
        calls.append(None)
        if len(calls) == 1:  # it has read version 7, and takes longer than the reload after it
            begun.set()
            other_done.wait(0.5)
            return Champions(dict.fromkeys(NAMES, 7), small)
        return Champions(dict.fromkeys(NAMES, 8), small)

    monkeypatch.setattr(serving, "champions", load)
    slow = Thread(target=server.post, args=("/reload",))
    slow.start()
    begun.wait(5)
    server.post("/reload")
    other_done.set()
    slow.join()
    assert server.get("/models").json() == {"model_versions": dict.fromkeys(NAMES, 8)}


def break_the_champion(how: str, client, small, folder: Path, monkeypatch) -> str:
    """Make loading fail for the last model, and for "one model" for the first. Returns a part of the message."""
    if how == "feature version":
        crown(client, "m3", log("m3", {**small["m3"], "feature_version": FEATURE_VERSION + 1}, folder))
        return "m3: the model needs feature version 2, this code has 1"
    if how == "damaged file":
        crown(client, "m3", log("m3", b"not a model", folder))
        return "m3: m3.joblib cannot be read as a model"
    if how == "no score":
        crown(client, "m3", log("m3", {"feature_version": FEATURE_VERSION}, folder))
        return "gives no score (KeyError)"
    if how == "no champion":
        client.delete_registered_model_alias("m3", "champion")
        return "m3 has no champion"

    step, error = {"mlflow down": ("get_registered_model", MlflowException),
                   "download refused": ("download_artifacts", HTTPError)}[how]

    def fail(*_, **__):
        raise error(f"no answer from http://user:{SECRET}@host")

    monkeypatch.setattr(MlflowClient, step, fail)
    return "MLflow does not answer"


FAULTS = ("feature version", "damaged file", "no score", "no champion", "mlflow down", "download refused")


@pytest.mark.parametrize("how", FAULTS)
def test_a_failed_reload_keeps_all_models(server, client, small, splits, tmp_path, monkeypatch, how):  # noqa: F811
    windows = windows_of(first_run(splits["train"]))[:41]
    before = [ask(server, endpoint, windows).json() for endpoint in ("score", "classify")]
    crown(client, "m1", log("m1", m1_train.fit(splits["train"], random_state=1), tmp_path))  # this one is fine
    message = break_the_champion(how, client, small, tmp_path, monkeypatch)
    answer = server.post("/reload")
    assert answer.status_code == 503 and message in answer.json()["detail"]
    assert "models in use stay" in answer.json()["detail"] and SECRET not in answer.text
    assert [ask(server, endpoint, windows).json() for endpoint in ("score", "classify")] == before


@pytest.mark.parametrize("how", FAULTS)
def test_the_server_does_not_start_without_all_models(server, client, small, tmp_path, monkeypatch, capsys, how):
    message = break_the_champion(how, client, small, tmp_path, monkeypatch)
    monkeypatch.setattr(command.uvicorn, "Server", lambda _: pytest.fail("the server started"))
    with pytest.raises(SystemExit) as exit_info:
        command.main(["--port", "0"])
    out, err = capsys.readouterr()
    assert exit_info.value.code == 2 and message in err and err.count("\n") == 1 and SECRET not in out + err


# Check 7

BETTER = {  # name -> changes of GOOD that beat it, and changes that do not
    "m1": ([{"validation_detected": 11, "validation_false_alarms": 9}, {"validation_known_source_detected": 11},
            {"validation_known_source_false_alarms": 4}],
           [{}, {"validation_detected": 9, "validation_false_alarms": 0}, {"validation_false_alarms": 6},
            {"validation_macro_f1": 1.0}]),
    "m2": ([{"validation_recall_sensor_spoofing": 1.0, "validation_false_alarms": 9}, {"validation_false_alarms": 4}],
           [{}, {"validation_recall_sensor_spoofing": 0.6, "validation_false_alarms": 0}, {"validation_detected": 20}]),
    "m3": ([{"validation_macro_f1": 0.91}], [{}, {"validation_macro_f1": 0.89}, {"validation_false_alarms": 0}]),
}


@pytest.mark.parametrize("name", NAMES)
def test_only_a_better_model_becomes_the_challenger(client, small, tmp_path, name):
    model = small[name]
    first = log(name, model, tmp_path)
    for _ in range(2):  # the second call changes nothing
        assert "version 1 is the challenger" in commands.register(client, name, first)
        assert aliases(client, name) == {"challenger": 1}
    commands.promote(client, [name], "first")
    assert aliases(client, name) == {"champion": 1}
    assert client.get_model_version(name, "1").tags == {commands.TAG: "first"}
    assert "champion already" in commands.register(client, name, first)

    better, worse = BETTER[name]
    for changes in worse:
        assert "not registered" in commands.register(client, name, log(name, model, tmp_path, **changes))
    assert aliases(client, name) == {"champion": 1} and len(client.search_model_versions(f"name='{name}'")) == 1
    for version, changes in enumerate(better, 2):
        assert "is the challenger" in commands.register(client, name, log(name, model, tmp_path, **changes))
        assert aliases(client, name) == {"champion": 1, "challenger": version}
    commands.promote(client, [name], "second")
    assert aliases(client, name) == {"champion": len(better) + 1}
    with pytest.raises(ValueError, match="no challenger"):
        commands.promote(client, [name], "third")
    with pytest.raises(ValueError, match="same validation runs"):
        commands.register(client, name, log(name, model, tmp_path, seeds=(23,), **better[-1]))


def test_an_interrupted_registration_can_be_repeated(client, small, tmp_path, monkeypatch):
    run_id = log("m1", small["m1"], tmp_path)
    for step in ("create_model_version", "set_registered_model_alias"):
        with monkeypatch.context() as patch:
            patch.setattr(client, step, lambda *_, **__: 1 / 0)
            with pytest.raises(ZeroDivisionError):
                commands.register(client, "m1", run_id)
    commands.register(client, "m1", run_id)
    assert aliases(client, "m1") == {"challenger": 1} and len(client.search_model_versions("name='m1'")) == 1
    with monkeypatch.context() as patch:  # no champion without its reason
        patch.setattr(client, "set_model_version_tag", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            commands.promote(client, ["m1"], "x")
    assert aliases(client, "m1") == {"challenger": 1}


def test_what_the_server_would_refuse_is_not_registered(client, small, tmp_path):
    good = small["m1"]
    for name, parts in (("m1", ("model", "features", "threshold")),
                        ("m2", ("models", "inputs", "as_change", "gap_weights", "thresholds")),
                        ("m3", ("model", "classes", "features", "m2_scales", "operator_ranges"))):
        for part in parts:
            broken = {key: value for key, value in small[name].items() if key != part}
            with pytest.raises(ValueError, match=f"{name}: the model of run .* gives no score"):
                commands.register(client, name, log(name, broken, tmp_path))
    for wrong, message in (({"feature_version": FEATURE_VERSION + 1}, "needs feature version"),
                           ({"sklearn_version": "0.1"}, "needs scikit-learn 0.1")):
        with pytest.raises(ValueError, match=message):
            commands.register(client, "m1", log("m1", {**good, **wrong}, tmp_path))
    with pytest.raises(ValueError, match="m1: run .* has no file model/m1.joblib"):
        commands.register(client, "m1", log("m2", small["m2"], tmp_path))  # the run of another model
    unfinished = log("m1", good, tmp_path)
    client.set_terminated(unfinished, "FAILED")
    with pytest.raises(ValueError, match="not finished"):
        commands.register(client, "m1", unfinished)
    deleted = log("m1", good, tmp_path)
    client.delete_run(deleted)
    with pytest.raises(ValueError, match="was deleted"):
        commands.register(client, "m1", deleted)
    with pytest.raises(ValueError, match="python -m training.m1"):
        commands.register(client, "m1", "0" * 32)
    assert aliases(client, "m1") == {} and not client.search_model_versions("name='m1'")


def test_a_promotion_moves_all_models_or_none(client, small, tmp_path):
    for name in ("m2", "m3"):
        commands.register(client, name, log(name, small[name], tmp_path))
    with pytest.raises(ValueError, match="m1 has no challenger"):
        commands.promote(client, ["m2", "m1"], "x")
    crown(client, "m1", log("m1", b"not a model", tmp_path), "challenger")
    with pytest.raises(ValueError, match="m1.joblib cannot be read"):
        commands.promote(client, ["m2", "m1"], "x")
    assert [aliases(client, name) for name in NAMES] == [{"challenger": 1}] * 3
    assert commands.promote(client, ["m2", "m3"], "x") == {"m2": 1, "m3": 1}


def test_the_commands(client, small, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(commands, "RESULTS", tmp_path / "results")
    for name in NAMES:
        (tmp_path / "results" / name).mkdir(parents=True)
        run_id = log(name, small[name], tmp_path)
        (tmp_path / "results" / name / "summary.json").write_text(json.dumps({"mlflow_run_id": run_id}))
    commands.main(["register"])
    commands.main(["promote", "m1", "m3", "--reason", "checked"])
    assert [aliases(client, name) for name in NAMES] == [{"champion": 1}, {"challenger": 1}, {"champion": 1}]
    capsys.readouterr()
    (tmp_path / "results/m1/summary.json").unlink()
    for argv in (["register", "m1"], ["promote", "m1", "--reason", "x"]):
        with pytest.raises(SystemExit) as exit_info:
            commands.main(argv)
        err = capsys.readouterr().err
        assert exit_info.value.code == 2 and err.startswith("error: ") and err.count("\n") == 1
    for argv in (["promote", "m1"], ["promote", "--reason", "x"], ["register", "m4"],
                 ["promote", "m2", "--reason", " "]):
        with pytest.raises(SystemExit) as exit_info:
            commands.main(argv)
        assert exit_info.value.code == 2


# Check 8

def test_the_real_mlflow(small, splits, tmp_path, monkeypatch):  # noqa: F811
    address = f"http://localhost:{os.environ.get('MLFLOW_PORT', '5001')}"
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    mlflow.set_tracking_uri(address)
    client, mark = MlflowClient(), f"test-{uuid.uuid4().hex}-"
    try:
        client.search_experiments(max_results=1)
    except MlflowException:
        mlflow.set_tracking_uri(None)
        skip_or_fail("no MLflow reachable")
    for module in (registry, commands):
        monkeypatch.setattr(module, "PREFIX", mark)
    try:
        for name in NAMES:
            run_id = log(name, small[name], tmp_path, experiment=mark)
            assert aliases(client, name) == {}
            for _ in range(2):
                commands.register(client, name, run_id)
            assert aliases(client, name) == {"challenger": 1}
            commands.promote(client, [name], "a test")
            assert aliases(client, name) == {"champion": 1}
            assert client.get_model_version(mark + name, "1").tags == {commands.TAG: "a test"}
            assert "not registered" in commands.register(client, name, log(name, small[name], tmp_path, mark))
        with pytest.raises(ValueError, match="has no file"):
            commands.register(client, "m1", run_id)
        server = TestClient(create_app(client))
        assert server.post("/reload").json() == {"model_versions": dict.fromkeys(NAMES, 1)}
        windows = windows_of(first_run(splits["train"]))[:41]
        assert ask(server, "classify", windows).json()["model_versions"] == {"m2": 1, "m3": 1}
    finally:
        for name in NAMES:
            if client.search_model_versions(f"name='{mark + name}'"):
                client.delete_registered_model(mark + name)
        if experiment := client.get_experiment_by_name(mark):
            for run in client.search_runs([experiment.experiment_id]):
                get_artifact_repository(run.info.artifact_uri).delete_artifacts()
                assert client.list_artifacts(run.info.run_id) == []
            client.delete_experiment(experiment.experiment_id)  # its empty entry stays in the trash of MLflow
        mlflow.set_tracking_uri(None)


# Check 9

@pytest.mark.parametrize("variable", ["MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI"])
@pytest.mark.parametrize("main, argv", [(command.main, []), (commands.main, ["register"]),
                                        (commands.main, ["promote", "m1", "--reason", "x"])])
def test_an_address_with_a_password_is_refused_before_any_request(monkeypatch, capsys, main, argv, variable):
    monkeypatch.setitem(sys.modules, "mlflow", None)  # an import would fail
    monkeypatch.setenv(variable, f"http://user:{SECRET}@localhost:1")
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    out, err = capsys.readouterr()
    assert exit_info.value.code == 2 and variable in err and err.count("\n") == 1 and SECRET not in out + err


def test_a_password_of_the_environment_is_never_shown(server, client, monkeypatch, capfd):
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "user")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", SECRET)
    ran = []
    monkeypatch.setattr(command.uvicorn.Server, "run", lambda self, sockets: ran.append(sockets[0].getsockname()))
    command.main(["--port", "0"])
    assert ran[0][0] == "127.0.0.1"
    shown = server.post("/reload").text
    mlflow.set_tracking_uri("http://localhost:1")
    for main, argv in ((command.main, []), (commands.main, ["promote", "m1", "--reason", "x"])):
        with pytest.raises(SystemExit) as exit_info:
            main(argv)
        assert exit_info.value.code == 2
    out, err = capfd.readouterr()
    assert SECRET not in shown + out + err and err.count("MLflow does not answer") == 2


# Check 10

def test_the_server_loads_no_offline_code():
    code = ("import sys, models.server, models.__main__; "
            "print(sorted({'training', 'evaluation', 'etl', 'simulator', 'psycopg'} & "
            "{name.split('.')[0] for name in sys.modules}))")
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr


def test_a_request_cannot_choose_a_model(server, client, monkeypatch):
    fetched = []
    monkeypatch.setattr(registry, "fetch", lambda client, name, run_id: fetched.append(run_id) or {})
    used = [registry.run_of(client, name, 1) for name in NAMES]
    assert server.post("/reload?run_id=x&name=/tmp/evil", json={"path": "/tmp/evil"}).status_code == 200
    assert fetched == used


def test_a_busy_port_is_a_one_line_error(server, capsys):
    import socket

    with socket.create_server(("127.0.0.1", 0)) as busy, pytest.raises(SystemExit) as exit_info:
        command.main(["--port", str(busy.getsockname()[1])])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and "cannot serve on port" in err and err.count("\n") == 1
