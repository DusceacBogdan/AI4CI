"""Tests of the online trigger. The check numbers are those of the brief. The ones that use `stack` need TimescaleDB."""

from __future__ import annotations

import json
import random
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import closing
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import numpy as np
import psycopg
import pyarrow as pa
import pytest
import uvicorn
import yaml

import evaluation.trigger as offline
from common.reference import load_reference
from common.schemas import AttackType
from etl.snapshots import Snapshot, attack_free, make_table
from evaluation.baselines import static_rules
from evaluation.metrics import alarm_columns, count_alarms, simulated_days
from features.windows import EPOCH, FEATURE_VERSION, WINDOW, build_rows
from ingestion import trigger as online
from ingestion.trigger import (
    CONFIG, M1, M2, NEEDED, QUIET, SETPOINT_RANGE, UNKNOWN_SOURCE, WRITE_COUNT, Answer, Database, Models, Settings,
    Thresholds, Trigger, Window, check, load_settings, main, rules,
)
from models import EMPTY, m2
from models import server as serving
from models.registry import NAMES, Champions
from simulator.run import simulate
from tests.test_attacks import attack, database, skip_or_fail  # noqa: F401  (database is a fixture)
from tests.test_features import ENGINEER, HMI, T0
from tests.test_ingestion import signal_handlers, stack  # noqa: F401  (fixtures)
from tests.test_m2 import few_trees, snapshots, splits  # noqa: F401  (fixtures)
from tests.test_model_server import first_run, small, windows_of  # noqa: F401  (small is a fixture)
from tests.test_simulator import config as plant_config

REPO = Path(__file__).resolve().parents[1]
PLCS = m2.PLCS
CHLORINE, PRESSURE = m2.ALARM_SENSORS
VERSIONS = dict.fromkeys(NAMES, 1)
THRESHOLDS = Thresholds(m1=0.6, m2={CHLORINE: 0.05, PRESSURE: 0.05})  # common ones, of the models in small as well
FILE = Thresholds(m1=0.9, m2={CHLORINE: 0.9, PRESSURE: 0.9})  # of the served model files. Nothing may use them to decide
SETTINGS = Settings(thresholds=THRESHOLDS, chosen_for={"m1": 1, "m2": 1}, model_thresholds=FILE)
SECRET = "hunter2"


def quiet_window(i=0, **changes) -> Window:
    """Window number i of a run without anything unusual. changes: PLC with _ -> features."""
    rows = {plc: {**features, **changes.get(plc.replace("-", "_"), {})} for plc, features in EMPTY.items()}
    return Window(T0 + i * WINDOW, rows, {FEATURE_VERSION})


def answer(i=0, m1=0.1, chlorine=0.0, pressure=0.0) -> Answer:
    scores = m1 if isinstance(m1, dict) else dict.fromkeys(PLCS, m1)
    return Answer(window_start=T0 + i * WINDOW, model_versions={"m1": 1, "m2": 1}, m1_scores=scores,
                  m2_residuals={**dict.fromkeys(m2.SENSORS, 9.0), CHLORINE: chlorine, PRESSURE: pressure},
                  thresholds=FILE)


# Checks 1, 6 and 12: what fires

@pytest.mark.parametrize("features, fired", [
    ({}, []),
    ({"unknown_source_commands": 1}, [UNKNOWN_SOURCE]),
    ({"sp_dosing_rate_sp": 45}, []), ({"sp_dosing_rate_sp": 65}, []),  # the ends of the range are inside
    ({"sp_dosing_rate_sp": 44}, [SETPOINT_RANGE]), ({"sp_dosing_rate_sp": 66}, [SETPOINT_RANGE]),
    ({"unknown_source_commands": 3, "sp_dosing_rate_sp": 200}, [UNKNOWN_SOURCE, SETPOINT_RANGE]),
    ({"sp_dosing_pump_mode": 0}, []),  # has no operator range
    ({"writes_single": 2}, []), ({"writes_multiple": 2}, []), ({"writes_single": 1, "writes_multiple": 1}, []),
    ({"writes_single": 3}, [WRITE_COUNT]), ({"writes_multiple": 3}, [WRITE_COUNT]),
    ({"writes_single": 2, "writes_multiple": 1}, [WRITE_COUNT]),
    ({"writes_single": 1, "writes_multiple": 2}, [WRITE_COUNT]),
    ({"writes_multiple": 2, "in_maintenance": 1}, []), ({"writes_multiple": 3, "in_maintenance": 1}, [WRITE_COUNT]),
    ({"writes_multiple": 2, "safe_mode": 1}, []), ({"writes_multiple": 3, "safe_mode": 1}, [WRITE_COUNT]),
])
def test_the_static_rules(features, fired):
    assert rules({**EMPTY["PLC-2"], **features}) == fired


@pytest.mark.parametrize("split", ["train", "validation", "trial"])
def test_normal_writes_stay_below_the_rule_also_in_planned_maintenance(splits, split):  # noqa: F811
    snapshot = splits[split]
    writes, free = offline.write_counts(snapshot), attack_free(snapshot)
    assert writes[free & (snapshot.column("in_maintenance") == 1)].max() > 0
    fired = np.array([WRITE_COUNT in rules({name: value for name, value in row.items() if value is not None})
                      for row in snapshot.table.to_pylist()])  # None: columns of the other PLCs
    assert not fired[free].any() and set(snapshot.column("label")[fired]) == {"command_flood"}
    assert set(snapshot.column("pump_on_last")[free & (snapshot.column("plc_id") == "PLC-1")]) >= {0, 1}


def test_a_score_at_its_threshold_fires_at_its_own_plc_only():
    below = np.nextafter(0.6, 0), np.nextafter(0.05, 0)
    found = check(quiet_window(), answer(m1={"PLC-1": 0.6, "PLC-2": below[0], "PLC-3": 0.1}, chlorine=0.05,
                                         pressure=below[1]), THRESHOLDS)
    assert {plc: f.inputs for plc, f in found.items()} == {"PLC-1": [M1], "PLC-2": [M2], "PLC-3": []}
    assert not any(f.unknown for f in found.values())  # PLC-1 has no alarm sensor, so nothing is missing there
    assert (found["PLC-2"].m1_score, found["PLC-2"].m2_residual, found["PLC-1"].m2_residual) == (below[0], 0.05, None)


def test_an_unknown_residual_is_neither_an_alert_nor_quiet():
    found = check(quiet_window(), answer(chlorine=None), THRESHOLDS)
    assert (found["PLC-2"].inputs, found["PLC-2"].unknown, found["PLC-3"].unknown) == ([], [M2], [])
    always = Thresholds(m1=0.6, m2={CHLORINE: 0.0, PRESSURE: 0.05})  # null must not count as 0
    assert check(quiet_window(), answer(chlorine=None), always)["PLC-2"].inputs == []


def test_a_threshold_of_none_never_fires():
    never = Thresholds(m1=None, m2={CHLORINE: None, PRESSURE: None})
    assert not any(f.inputs or f.unknown for f in check(quiet_window(), answer(m1=9, chlorine=9, pressure=9), never).values())


def test_without_the_models_the_rules_go_on_and_the_rest_is_unknown():
    found = check(quiet_window(PLC_2={"sp_dosing_rate_sp": 150}), None, THRESHOLDS)
    assert {plc: f.inputs for plc, f in found.items()} == {"PLC-1": [], "PLC-2": [SETPOINT_RANGE], "PLC-3": []}
    assert {plc: f.unknown for plc, f in found.items()} == {"PLC-1": [M1], "PLC-2": [M1, M2], "PLC-3": [M1, M2]}


# Check 5: every way in which the models can be silent

class FakeServer:
    """Answers POST /score with whatever reply holds: (status, body) or a function of the request. None: no answer."""

    def __init__(self):
        fake = self
        self.reply, self.requests = None, []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                fake.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                reply = fake.reply(fake.requests[-1]) if callable(fake.reply) else fake.reply
                if reply is None:
                    time.sleep(0.6)
                    return
                status, content = reply
                self.send_response(status)
                self.send_header("Location", "/elsewhere")
                self.end_headers()
                self.wfile.write(content if isinstance(content, bytes) else json.dumps(content).encode())

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"


@pytest.fixture
def fake():
    server = FakeServer()
    yield server
    server.http.shutdown()
    server.http.server_close()


def good(request: dict, **changes) -> tuple[int, dict]:
    newest = max(row["window_start"] for row in request["rows"])
    return 200, {**answer().model_dump(mode="json"), "window_start": newest, **changes}


OTHER = Thresholds(m1=0.7, m2=FILE.m2).model_dump()
FAULTS = {  # name -> (reply, part of the reason)
    "hangs": (None, "no answer from the model server (ReadTimeout)"),
    "refuses the rows": ((422, {"detail": "x"}), "status 422"),
    "fails": ((500, b"Traceback"), "status 500"),
    "sends elsewhere": ((307, b""), "status 307"),
    "no JSON": ((200, b"<html>"), "not for this window"),
    "a score is missing": (lambda r: good(r, m1_scores={"PLC-1": 0.1}), "not for this window"),
    "a score is null": (lambda r: good(r, m1_scores=dict.fromkeys(PLCS)), "not for this window"),
    "a residual is missing": (lambda r: good(r, m2_residuals={CHLORINE: 0.0}), "not for this window"),
    "another window": (lambda r: good(r, window_start="2026-12-01T07:00:00Z"), "not for this window"),
    "another version": (lambda r: good(r, model_versions={"m1": 2, "m2": 1}), "belong to other models"),
    "same version, other model": (lambda r: good(r, thresholds=OTHER), "belong to other models"),
}


@pytest.mark.parametrize("name", FAULTS)
def test_every_fault_of_the_server_is_a_silent_model(fake, monkeypatch, name):
    monkeypatch.setattr(online, "TIMEOUT_S", 0.3)
    fake.reply, reason = FAULTS[name]
    with pytest.raises(ValueError) as error:
        Models(fake.url, SETTINGS).ask([quiet_window(i) for i in range(5)], False)
    assert reason in str(error.value) and "\n" not in str(error.value)
    fake.reply = good
    assert Models(fake.url + "/", SETTINGS).ask([quiet_window()], True).m1_scores["PLC-1"] == 0.1


@pytest.mark.parametrize("url", [f"http://user:{SECRET}@127.0.0.1:1", f"ht!tp://{SECRET}", f"http://[{SECRET}", SECRET])
def test_a_password_in_the_address_is_never_shown(url):
    with pytest.raises(ValueError) as error:
        Models(url, SETTINGS).ask([quiet_window()], True)
    assert SECRET not in str(error.value) and "no answer from the model server" in str(error.value)


def test_the_request_holds_the_features_as_they_are_stored(fake):
    """Also the flags of safe mode and maintenance, which a model may ignore."""
    fake.reply = good
    windows = [quiet_window(i, PLC_2={"safe_mode": 1, "safe_mode_any": 1, "in_maintenance": 1}) for i in range(2)]
    Models(fake.url, SETTINGS).ask(windows, True)
    assert [row["features"] for row in fake.requests[0]["rows"]] == [f for w in windows for f in w.rows.values()]


def test_rows_with_other_features_are_not_sent(fake):
    fake.reply = good
    with pytest.raises(ValueError, match="other features"):
        Models(fake.url, SETTINGS).ask([quiet_window()._replace(versions={FEATURE_VERSION + 1}), quiet_window(1)], True)
    assert not fake.requests


# Check 3: the common limit

def test_m1_gets_the_lowest_threshold_within_the_common_limit(splits, small):  # noqa: F811
    # M2 with lower thresholds, so that it uses up a part of the limit
    small = {**small, "m2": {**small["m2"], "thresholds": {CHLORINE: 0.005, PRESSURE: 0.01}}}
    snapshot, models = splits["validation"], Champions(VERSIONS, small)
    scores = offline.score(models, snapshot.table)
    assert np.isnan(scores.m2[snapshot.column("plc_id") == "PLC-1"]).all()  # not known is not 0
    limit = 4 / simulated_days(snapshot)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(offline, "LIMIT", limit)
        common, own = offline.choose(models, snapshot, scores)
    assert own.m1 == 0.6 and common.m2 == own.m2 == small["m2"]["thresholds"]

    def false_alarms(threshold) -> int:
        flags = offline.fired(snapshot, scores, Thresholds(m1=threshold, m2=own.m2))
        return count_alarms(*alarm_columns(snapshot), np.any(list(flags.values()), axis=0))[1]

    assert 0 < false_alarms(None) < 4  # those of M2 and the rules
    assert false_alarms(common.m1) <= 4 < false_alarms(scores.m1[scores.m1 < common.m1].max())


def test_offline_a_score_at_its_threshold_fires_as_well(splits, small):  # noqa: F811
    snapshot = splits["validation"]
    scores, plcs = offline.score(Champions(VERSIONS, small), snapshot.table), snapshot.column("plc_id")
    highest = {sensor: float(np.nanmax(scores.m2[plcs == m2.SENSOR_COLUMNS[sensor][0]])) for sensor in THRESHOLDS.m2}
    flags = offline.fired(snapshot, scores, Thresholds(m1=float(scores.m1.max()), m2=highest))
    assert flags[M1].any() and set(plcs[flags[M2]]) == {"PLC-2", "PLC-3"}


def test_offline_writes_are_counted_as_online(splits, small):  # noqa: F811
    snapshot = splits["validation"]
    scores = offline.score(Champions(VERSIONS, small), snapshot.table)
    counts = [(single, multiple) for single in range(4) for multiple in range(4)]
    table = snapshot.table
    for i, name in enumerate(("writes_single", "writes_multiple")):
        values = np.array([counts[row % len(counts)][i] for row in range(len(table))])
        table = table.set_column(table.column_names.index(name), name, pa.array(values, table.schema.field(name).type))
    flags = offline.fired(Snapshot(table, [], {}), scores, THRESHOLDS)[WRITE_COUNT]
    empty = EMPTY["PLC-1"]
    assert [bool(flag) for flag in flags[:len(counts)]] == [
        rules({**empty, "writes_single": a, "writes_multiple": b}) == [WRITE_COUNT] for a, b in counts]


def test_the_static_rules_alone_find_a_flood_from_a_known_address_but_no_scan(splits, small):  # noqa: F811
    snapshot = splits["validation_known_source"]
    flags = offline.fired(snapshot, offline.score(Champions(VERSIONS, small), snapshot.table), THRESHOLDS)
    found = offline.detectors(snapshot, flags)["Static rules alone"]["per_type"]
    assert (found["command_flood"]["detected"], found["reconnaissance"]["detected"]) == (1, 0)


def test_the_limit_of_writes_is_checked_against_the_training_data(splits, small, monkeypatch):  # noqa: F811
    monkeypatch.setattr(offline, "load_snapshots", lambda *args: splits)
    monkeypatch.setattr(offline, "MOST_WRITES", 99)
    with pytest.raises(ValueError, match="MOST_WRITES is 99"):
        offline.choose_command(Champions(VERSIONS, small))


def test_the_thresholds_in_the_repository_can_be_read_and_errors_are_one_line(tmp_path, capsys):
    settings = load_settings(REPO / CONFIG)
    summary = json.loads((REPO / offline.OUT / "summary.json").read_text())
    assert settings.model_dump() == {"thresholds": summary["thresholds"], "chosen_for": summary["model_versions"],
                                     "model_thresholds": summary["model_thresholds"]}  # the file is not edited by hand
    assert settings.thresholds.m2.keys() == set(m2.ALARM_SENSORS) and settings.chosen_for.keys() == {"m1", "m2"}
    raw = yaml.safe_load((REPO / CONFIG).read_text())
    sensor = {**raw, "thresholds": {**raw["thresholds"], "m2": {"PLC-9 taste": 1.0}}}
    for content in ("[", "a: 1", yaml.safe_dump({**raw, "extra": 1}), yaml.safe_dump(sensor)):
        (tmp_path / "t.yaml").write_text(content)
        with pytest.raises(SystemExit) as stop:
            main(["--config", str(tmp_path / "t.yaml")])
        error = capsys.readouterr().err
        assert stop.value.code == 2 and error.startswith("error: cannot read the thresholds") and error.count("\n") == 1


# Check 8

def test_the_trigger_loads_no_offline_code():
    code = ("import sys, ingestion.trigger; "
            "sys.exit(any(m.split('.')[0] in ('etl', 'evaluation', 'training', 'simulator') for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], cwd=REPO).returncode == 0


# With the database

@pytest.fixture
def plant(stack, monkeypatch):  # noqa: F811
    """(admin connection, prefix for run ids). The trigger sees only runs with this prefix."""
    _, _, admin, prefix = stack
    monkeypatch.setattr(online, "IDLE_S", 0.02)
    waiting = Database.waiting
    monkeypatch.setattr(Database, "waiting", lambda self: [r for r in waiting(self) if r[0].startswith(prefix)])
    if not admin.execute("SELECT pg_try_advisory_xact_lock(%s)", (online.LOCK_ID,)).fetchone()[0]:
        skip_or_fail("a trigger process is running on this database")
    try:
        yield admin, prefix
    finally:
        for table in ("alerts", "incidents", "trigger_windows"):
            admin.execute(f"DELETE FROM {table} WHERE starts_with(run_id, %s)", (prefix,))


@pytest.fixture
def model_server(small, monkeypatch):  # noqa: F811
    """The address of the real model server with small models."""
    served = {**small, "m1": {**small["m1"], "threshold": FILE.m1}, "m2": {**small["m2"], "thresholds": FILE.m2}}
    monkeypatch.setattr(serving, "champions", lambda client: Champions(VERSIONS, served))
    server = uvicorn.Server(uvicorn.Config(serving.create_app(None), port=0, log_level="error"))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join()


@pytest.fixture
def config(tmp_path) -> str:
    path = tmp_path / "trigger.yaml"
    path.write_text(yaml.safe_dump(SETTINGS.model_dump()))
    return str(path)


def close_windows(admin, run_id: str, windows: list[Window]) -> None:
    """What ingestion does when windows close."""
    with admin.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO window_features (window_start, window_end, plc_id, run_id, feature_version, features,"
            " computed_online) VALUES (%s, %s, %s, %s, %s, %s, true)",
            [(w.start, w.start + WINDOW, plc, run_id, FEATURE_VERSION, json.dumps(features))
             for w in windows for plc, features in w.rows.items()])


def recorded(table: pa.Table) -> list[Window]:
    """The windows of a run, as ingestion stores them."""
    return [Window(rows[0]["window_start"], {row["plc_id"]: {name: row[name] for name in EMPTY[row["plc_id"]]}
                                             for row in rows}, {FEATURE_VERSION}) for rows in windows_of(table)]


def stored(admin, run_id: str) -> dict[str, list[tuple]]:
    """Everything that the trigger wrote about a run, without ids and wall clock times."""
    return {"alerts": admin.execute(
        "SELECT window_start, a.plc_id, a.inputs, m1_score, m2_residual, model_versions, opened_at FROM alerts a"
        " JOIN incidents USING (incident_id) WHERE a.run_id = %s ORDER BY 1, 2", (run_id,)).fetchall(),
        "incidents": admin.execute(
        "SELECT opened_at, plc_id, closed_at, status, inputs, last_alert_at, quiet_windows FROM incidents"
        " WHERE run_id = %s ORDER BY 1, 2", (run_id,)).fetchall(),
        "windows": admin.execute("SELECT window_start, unknown, problem, model_versions FROM trigger_windows"
                                 " WHERE run_id = %s ORDER BY 1", (run_id,)).fetchall()}


# Checks 1 and 2

def test_online_alerts_and_incidents_are_those_of_the_offline_calculation(
        plant, model_server, config, splits, small, capsys):  # noqa: F811
    admin, prefix = plant
    seen, kinds = set(), Counter()
    runs = {split: first_run(splits[split]) for split in ("train", "validation_known_source", "trial", "sweep")}
    for split, table in runs.items():
        close_windows(admin, prefix + split, recorded(table))
    main(["--models", model_server, "--config", config, "--drain"])
    for split, table in runs.items():
        snapshot = Snapshot(table, [], {})
        scores = offline.score(Champions(VERSIONS, small), table)
        flags = offline.fired(snapshot, scores, THRESHOLDS)
        alerts, incidents = offline.offline_alerts(snapshot, scores, flags)
        result = offline.read_online(prefix + split)
        assert alerts and offline.differences(result, alerts, incidents) == []
        kinds.update(name for inputs, *_ in alerts.values() for name in inputs)

        # The comparison itself is not blind.
        key = next(iter(result.alerts))
        assert offline.differences(result, {k: v for k, v in alerts.items() if k != key}, incidents)
        assert offline.differences(result, {**alerts, key: (alerts[key][0], alerts[key][1] + 1e-6, alerts[key][2])}, incidents)
        assert offline.differences(result, alerts, set(list(incidents)[1:]))
        for name in ("safe_mode_any", "in_maintenance", "label"):
            seen |= {(name, value) for value in set(table[name].to_pylist())}
        seen |= {("pump", value) for value in table["pump_on_last"].to_pylist()}
    assert kinds.keys() == {UNKNOWN_SOURCE, SETPOINT_RANGE, WRITE_COUNT, M1, M2}
    assert {("pump", 0), ("pump", 1), ("safe_mode_any", 1), ("safe_mode_any", 0), ("in_maintenance", 1)} <= seen
    assert {("label", kind.value) for kind in AttackType} <= seen
    output = capsys.readouterr().out
    assert "INCIDENT" in output and "SILENT" not in output and " 0 of them without the models" in output


# Check 6, in the database

def test_lost_readings_are_unknown_for_five_windows(plant, model_server, config, splits):  # noqa: F811
    admin, run_id = plant
    windows = recorded(first_run(splits["train"]))[40:60]
    lost = {name: None for name, value in EMPTY["PLC-2"].items() if value is None}
    windows[10].rows["PLC-2"].update(lost)
    close_windows(admin, run_id, windows)
    main(["--models", model_server, "--config", config, "--drain"])
    unknown = [row[1] for row in stored(admin, run_id)["windows"]]
    assert unknown[:5] == [["PLC-2 m2", "PLC-3 m2"]] * 4 + [[]]  # the start of the run
    assert unknown[5:16] == [[]] * 5 + [["PLC-2 m2"]] * 5 + [[]]


# Check 7

def play(admin, run_id, fake, config, steps, capsys=None) -> list[tuple]:
    """Check one window per step. A step holds the changes of quiet_window(), and under "answer" those of answer(), or
    None for silent models. Returns (plc, first window, last window or None if open, inputs) of every incident.
    """
    replies = []
    for i, step in enumerate(steps):
        changes = step.pop("answer", {})
        close_windows(admin, run_id, [quiet_window(i, **step)])
        replies.append((500, b"") if changes is None else (200, answer(i, **changes).model_dump(mode="json")))
    fake.reply = lambda request: replies[round((datetime_of(request) - T0) / WINDOW)]
    main(["--models", fake.url, "--config", config, "--drain"])
    return [(plc, (opened - T0) // WINDOW, closed and (closed - T0) // WINDOW - 1, inputs)
            for opened, plc, closed, _, inputs, *_ in stored(admin, run_id)["incidents"]]


def datetime_of(request: dict):
    return max(online.datetime.fromisoformat(row["window_start"]) for row in request["rows"])


SCAN = {"PLC_2": {"unknown_source_commands": 1}}
QUIET_STEP = {}


def steps_of(length: int, **at) -> list[dict]:
    """Quiet windows, except for those in at: number with _ -> step."""
    return [dict(at.get(f"_{i}", QUIET_STEP)) for i in range(length)]


@pytest.mark.parametrize("second, incidents", [
    (QUIET, [("PLC-2", 0, None, [UNKNOWN_SOURCE])]),  # 10 windows between the two alerts
    (QUIET + 1, [("PLC-2", 0, 0, [UNKNOWN_SOURCE]), ("PLC-2", QUIET + 1, None, [UNKNOWN_SOURCE])]),
])
def test_an_incident_ends_after_11_windows_without_an_alert(plant, fake, config, second, incidents):
    admin, run_id = plant
    assert play(admin, run_id, fake, config, steps_of(second + 1, _0=SCAN, **{f"_{second}": SCAN})) == incidents


def test_plcs_and_runs_never_share_an_incident(plant, fake, config):
    admin, prefix = plant
    both = {**SCAN, "PLC_3": {"unknown_source_commands": 1}}
    assert play(admin, prefix + "a", fake, config, [both]) == [
        (plc, 0, None, [UNKNOWN_SOURCE]) for plc in ("PLC-2", "PLC-3")]
    assert play(admin, prefix + "b", fake, config, [SCAN, {"answer": {"chlorine": 1.0}}]) == [
        ("PLC-2", 0, None, [M2, UNKNOWN_SOURCE])]
    assert admin.execute("SELECT count(DISTINCT incident_id) FROM alerts WHERE starts_with(run_id, %s)",
                         (prefix,)).fetchone()[0] == 3


# Checks 5 and 6: silence is not quiet

@pytest.mark.parametrize("silence", [{"answer": None}, {"answer": {"chlorine": None}}])
def test_silence_does_not_end_an_incident_of_the_silent_input(plant, fake, config, silence):
    admin, prefix = plant
    spoofing = {"answer": {"chlorine": 1.0}}
    steps = [spoofing, *(dict(silence) for _ in range(30)), *steps_of(QUIET - 1)]
    assert play(admin, prefix + "a", fake, config, [dict(s) for s in steps]) == [("PLC-2", 0, None, [M2])]
    assert play(admin, prefix + "b", fake, config, [dict(s) for s in steps] + [{}]) == [("PLC-2", 0, 0, [M2])]
    # An incident of a rule can end meanwhile, because the rules still have an answer.
    assert play(admin, prefix + "c", fake, config, [dict(SCAN), *(dict(silence) for _ in range(QUIET))]) == [
        ("PLC-2", 0, 0, [UNKNOWN_SOURCE])]


@pytest.mark.parametrize("plc, source, code", [
    ("PLC-2", HMI, "writes_single"), ("PLC-3", HMI, "writes_single"),
    ("PLC-2", ENGINEER, "writes_multiple"), ("PLC-3", ENGINEER, "writes_multiple")])
def test_a_second_flood_from_a_known_address_is_found_without_the_models(plant, config, plc, source, code):
    admin, run_id = plant
    floods = [attack("command_flood", start=start, target=plc, src_ip=source) for start in ("20m", "40m")]
    run = simulate(plant_config(seed=41, duration="1h", attacks=floods))
    rows = build_rows(load_reference(offline.PLANT), [event for _, event in run.telemetry + run.modbus])
    windows = recorded(make_table(run.run_id, rows, run.attacks))
    assert max(w.rows[plc][code] for w in windows) > 100
    close_windows(admin, run_id, windows)
    main(["--models", "http://127.0.0.1:1", "--config", config, "--drain"])
    incidents = stored(admin, run_id)["incidents"]
    assert [(row[1], row[4]) for row in incidents] == [(plc, [WRITE_COUNT])] * 2
    for (opened, *_), record in zip(incidents, run.attacks):
        assert opened <= record.start_ts < opened + 2 * WINDOW


def test_silent_models_are_shown_everywhere_and_the_rules_give_the_same_alerts(plant, fake, config, capsys):
    admin, run_id = plant
    high = {"PLC_2": {"sp_dosing_rate_sp": 150}}
    play(admin, run_id, fake, config, [
        {}, {**high, "answer": None}, {**SCAN, "answer": None}, {**high, "answer": {"m1": 0.7}}])
    result = stored(admin, run_id)
    everything = [f"{plc} {name}" for plc in PLCS for name in (M1, M2) if (plc, name) != ("PLC-1", M2)]
    problem = "the model server answered with status 500"
    assert [row[1:] for row in result["windows"]] == [
        ([], None, {"m1": 1, "m2": 1}), (everything, problem, None), (everything, problem, None),
        ([], None, {"m1": 1, "m2": 1})]
    alerts = [row[1:6] for row in result["alerts"]]
    assert alerts[:2] == [("PLC-2", [SETPOINT_RANGE], None, None, None), ("PLC-2", [UNKNOWN_SOURCE], None, None, None)]
    assert alerts[3] == ("PLC-2", [SETPOINT_RANGE, M1], 0.7, 0.0, {"m1": 1, "m2": 1})
    output = capsys.readouterr().out
    assert output.count("MODELS SILENT") == 1 and "the models answer again, 2 windows were checked without" in output
    assert "models silent" in output and "4 windows checked, 2 of them without the models" in output


# Check 4

class Crash(Exception):
    pass


def test_stops_at_any_point_leave_the_same_alerts(plant, model_server, config, splits, monkeypatch):  # noqa: F811
    admin, prefix = plant
    windows = recorded(first_run(splits["trial"]))[:120]
    for run in "ab":
        close_windows(admin, prefix + run, windows)
    waiting = Database.waiting

    def only(run):
        monkeypatch.setattr(Database, "waiting", lambda self: [r for r in waiting(self) if r[0] == prefix + run])

    only("a")
    main(["--models", model_server, "--config", config, "--drain"])
    expected = stored(admin, prefix + "a")
    assert len(expected["incidents"]) >= 2 and expected["incidents"][0][3] == "closed"

    only("b")
    crashes = 0
    while True:
        db = Database()
        trigger, step = Trigger(db, Models(model_server, SETTINGS)), [0]
        store, transaction = db.store, db.conn.transaction

        class Stopped:
            """A transaction that is lost just before its commit."""
            def __enter__(self):
                self.real = transaction()
                return self.real.__enter__()

            def __exit__(self, *exc):
                if step[0] > 7:
                    self.real.__exit__(Crash, Crash(), None)
                    raise Crash
                return self.real.__exit__(*exc)

        def crash_soon(*args):
            step[0] += 1
            lines = store(*args)
            if step[0] > 7:  # after the commit
                raise Crash
            return lines

        db.store = crash_soon
        if crashes % 2:
            db.conn.transaction = Stopped
        try:
            trigger.run(drain=True)
            break
        except Crash:
            crashes += 1
        finally:
            db.conn.close()
    assert crashes > 10
    assert stored(admin, prefix + "b") == expected


def test_a_killed_process_is_continued_by_the_next_one(plant, model_server, config, splits, monkeypatch):  # noqa: F811
    admin, prefix = plant
    windows = recorded(first_run(splits["trial"]))
    close_windows(admin, prefix + "a", windows)
    main(["--models", model_server, "--config", config, "--drain"])

    close_windows(admin, prefix + "b", windows)
    code = ("import sys; from ingestion.trigger import Database, main; real = Database.waiting; "
            f"Database.waiting = lambda self: [r for r in real(self) if r[0] == {prefix + 'b'!r}]; main(sys.argv[1:])")
    kills, rng, deadline = 0, random.Random(0), time.monotonic() + 30
    while (before := len(stored(admin, prefix + "b")["windows"])) < len(windows) - 45:
        process = subprocess.Popen([sys.executable, "-c", code, "--models", model_server, "--config", config], cwd=REPO,
                                   stdout=subprocess.DEVNULL)
        try:
            target = before + rng.randint(5, 25)
            while len(stored(admin, prefix + "b")["windows"]) < target:
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
        finally:
            process.send_signal(signal.SIGKILL)
            process.wait()
        kills += 1
        while not admin.execute("SELECT pg_try_advisory_xact_lock(%s)", (online.LOCK_ID,)).fetchone()[0]:
            time.sleep(0.01)  # until the server notices that the process is gone
    main(["--models", model_server, "--config", config, "--drain"])
    assert kills >= 3 and stored(admin, prefix + "b") == stored(admin, prefix + "a")


def test_windows_that_close_later_are_checked_with_those_before(plant, fake, config):
    admin, run_id = plant
    fake.reply = good
    db = Database()
    with closing(db.conn):
        trigger = Trigger(db, Models(fake.url, SETTINGS))
        thread = Thread(target=trigger.run)
        thread.start()
        for i in range(7):
            close_windows(admin, run_id, [quiet_window(i)])
            deadline = time.monotonic() + 5
            while len(fake.requests) <= i:
                assert time.monotonic() < deadline
                time.sleep(0.005)
        trigger.stopping = True
        thread.join()
    sent = [(sorted({row["window_start"] for row in r["rows"]}), r["from_run_start"]) for r in fake.requests]
    starts = [quiet_window(i).start.isoformat() for i in range(7)]
    assert sent == [(starts[max(0, i - NEEDED + 1):i + 1], i < NEEDED - 1) for i in range(7)]


def test_a_backlog_longer_than_one_read_is_checked_in_order(plant, fake, config, monkeypatch):
    admin, run_id = plant
    monkeypatch.setattr(online, "BATCH", 3)
    fake.reply = good
    close_windows(admin, run_id, [quiet_window(i) for i in range(20)])
    main(["--models", fake.url, "--config", config, "--drain"])
    assert [datetime_of(r) for r in fake.requests] == [quiet_window(i).start for i in range(20)]
    assert [r["from_run_start"] for r in fake.requests] == [True] * 4 + [False] * 16


def test_windows_of_the_offline_etl_are_not_checked(plant):
    admin, run_id = plant
    close_windows(admin, run_id, [quiet_window()])
    admin.execute("UPDATE window_features SET computed_online = false WHERE run_id = %s", (run_id,))
    db = Database()
    with closing(db.conn):
        assert (db.waiting(), db.windows(run_id, None)) == ([], [])


# Check 8, and errors

def test_only_one_trigger_per_database_and_it_works_as_app_role(plant, config, capsys):
    db = Database()
    with closing(db.conn):
        assert db.conn.execute("SELECT current_user").fetchone()[0] == "app_role" and db.lock()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            db.conn.execute("SELECT * FROM ground_truth.attack_registry")
        with pytest.raises(SystemExit) as stop:
            main(["--config", config, "--drain"])
    assert stop.value.code == 2 and capsys.readouterr().err == (
        "error: another trigger process is already running on this database\n")


def test_no_password_in_the_output_or_in_a_row(plant, config, monkeypatch, capfd):
    admin, run_id = plant
    close_windows(admin, run_id, [quiet_window()])
    main(["--models", f"http://user:{SECRET}@127.0.0.1:1", "--config", config, "--drain"])
    assert SECRET not in str(stored(admin, run_id))
    monkeypatch.setenv("APP_DB_PASSWORD", SECRET)
    with pytest.raises(SystemExit) as stop:
        main(["--config", config, "--drain"])
    output = "".join(capfd.readouterr())
    assert stop.value.code == 2 and "MODELS SILENT" in output and "cannot reach the database" in output
    assert SECRET not in output


@pytest.mark.parametrize("name", ["TIMESCALE_HOST", "POSTGRES_DB"])
def test_an_address_in_a_wrong_setting_is_never_shown(monkeypatch, config, capfd, name):
    for variable in ("POSTGRES_DB", "APP_DB_PASSWORD"):
        monkeypatch.setenv(variable, "x")
    monkeypatch.setenv(name, f"postgres://user:{SECRET}@127.0.0.1:1/plant")
    with pytest.raises(SystemExit) as stop:
        main(["--config", config])
    output = "".join(capfd.readouterr())
    assert stop.value.code == 2 and name in output and SECRET not in output and output.count("\n") == 1


def test_a_new_reason_for_silence_is_printed(plant, fake, config, capsys):
    admin, run_id = plant
    replies = [lambda r: (500, b"")] * 2 + [lambda r: good(r, model_versions={"m1": 2, "m2": 1})] * 2
    fake.reply = lambda request: replies[len(fake.requests) - 1](request)
    close_windows(admin, run_id, [quiet_window(i) for i in range(4)])
    main(["--models", fake.url, "--config", config, "--drain"])
    output = capsys.readouterr().out
    assert output.count("MODELS SILENT") == 2 and "status 500" in output and "belong to other models" in output


def test_a_lost_connection_ends_the_trigger_with_one_line(plant, fake, config, capsys):
    admin, run_id = plant

    def cut(request):
        admin.execute("SELECT pg_terminate_backend(pid) FROM pg_locks WHERE locktype = 'advisory' AND objid = %s",
                      (online.LOCK_ID,))  # only the trigger, not other clients with this role
        return good(request)

    fake.reply = cut
    close_windows(admin, run_id, [quiet_window()])
    with pytest.raises(SystemExit) as stop:
        main(["--models", fake.url, "--config", config, "--drain"])
    error = capsys.readouterr().err
    assert stop.value.code == 2 and error.startswith("error: the database failed") and error.count("\n") == 1
    assert stored(admin, run_id) == {"alerts": [], "incidents": [], "windows": []}


def test_an_older_database_gets_the_command_that_updates_it(plant, config, monkeypatch, capsys):
    monkeypatch.setattr(Database, "waiting", lambda self: self.conn.execute("SELECT nothing FROM trigger_windows"))
    with pytest.raises(SystemExit) as stop:
        main(["--config", config, "--drain"])
    assert stop.value.code == 2 and "003_trigger.sql" in capsys.readouterr().err


# Check 11

def test_the_schema_file_can_run_again_on_a_database_with_alerts(plant, fake, config):
    admin, run_id = plant
    play(admin, run_id, fake, config, [SCAN])
    before = stored(admin, run_id)
    for _ in range(2):
        admin.execute((REPO / "db/init/003_trigger.sql").read_text())
    assert stored(admin, run_id) == before
