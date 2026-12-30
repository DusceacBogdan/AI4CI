"""The online trigger: python -m ingestion.trigger [--drain] (Milestone 2, sections 3.2 and 4.1)

Checks every closed window with the static rules, M1 and M2, writes alerts and groups them into incidents.
docs/briefs/online-trigger.md has the design. Needs the variables POSTGRES_DB and APP_DB_PASSWORD of .env.
"""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import closing
from datetime import datetime
from itertools import groupby
from statistics import median
from typing import NamedTuple, Optional

import psycopg
import requests
import yaml
from psycopg.types.json import Jsonb
from pydantic import AwareDatetime, BaseModel, FiniteFloat, ValidationError

from common.reference import Strict, read_yaml
from common.registers import REGISTERS
from common.schemas import PLC_IDS
from features.windows import EPOCH, FEATURE_VERSION, WINDOW
from ingestion.__main__ import run_until_stopped
from ingestion.storage import connect
from models.m2 import AVERAGED, SENSOR_COLUMNS

CONFIG = "configs/trigger.yaml"
LOCK_ID = 20261230  # advisory lock of the trigger, any fixed number
NEEDED = AVERAGED + 1  # windows in a request: a residual also needs the window before
BATCH = 100  # new windows of a run in one read
IDLE_S = 0.5
# ponytail: for each read of an answer, not for the whole one. A server that sends single bytes could hold a window longer.
TIMEOUT_S = 1
QUIET = 11  # windows without an alert end an incident. evaluation/metrics.py groups alarms in the same way
SCHEMA_COMMAND = ("docker compose exec timescaledb sh -c 'psql -U \"$POSTGRES_USER\" -d \"$POSTGRES_DB\" "
                  "-f /docker-entrypoint-initdb.d/003_trigger.sql'")

MOST_WRITES = 2  # to one PLC in a window: the most in any attack-free window of train. evaluation/trigger.py checks it

UNKNOWN_SOURCE, SETPOINT_RANGE, WRITE_COUNT, M1, M2 = "unknown_source", "setpoint_range", "write_count", "m1", "m2"


class Thresholds(Strict):
    """A score at its threshold or above fires. None: no score reaches it."""

    m1: Optional[FiniteFloat]
    m2: dict[str, Optional[FiniteFloat]]  # alarm sensor -> threshold


class Settings(Strict):
    """configs/trigger.yaml. evaluation/trigger.py writes it."""

    thresholds: Thresholds  # common ones, for all inputs together
    chosen_for: dict[str, int]  # model versions
    model_thresholds: Thresholds  # those in the files of these models. Every MLflow counts its own versions


class Answer(BaseModel):
    """Of POST /score."""

    window_start: AwareDatetime
    model_versions: dict[str, int]
    m1_scores: dict[str, FiniteFloat]
    m2_residuals: dict[str, Optional[FiniteFloat]]
    thresholds: Thresholds


class Window(NamedTuple):
    start: datetime
    rows: dict[str, dict]  # PLC -> features
    versions: set[int]  # of the features


class Finding(NamedTuple):
    """What the inputs say about one PLC in one window."""

    inputs: list[str]  # that fired
    unknown: list[str]  # without an answer
    m1_score: Optional[float]
    m2_residual: Optional[float]


def rules(features: dict) -> list[str]:
    outside = any(not r.operator_range[0] <= features[f"sp_{r.name}"] <= r.operator_range[1]
                  for r in REGISTERS if r.operator_range and f"sp_{r.name}" in features)
    writes = features["writes_single"] + features["writes_multiple"]
    return ([UNKNOWN_SOURCE] * (features["unknown_source_commands"] > 0) + [SETPOINT_RANGE] * outside
            + [WRITE_COUNT] * (writes > MOST_WRITES))


def check(window: Window, answer: Optional[Answer], thresholds: Thresholds) -> dict[str, Finding]:
    """PLC -> finding. answer: None if the models are silent."""
    sensor_of = {SENSOR_COLUMNS[sensor][0]: sensor for sensor in thresholds.m2}
    findings = {}
    for plc, features in window.rows.items():
        inputs, unknown, values = rules(features), [], {}
        for name, value, threshold in (
                (M1, answer and answer.m1_scores[plc], thresholds.m1),
                (M2, answer and answer.m2_residuals[sensor_of[plc]] if plc in sensor_of else None,
                 thresholds.m2.get(sensor_of.get(plc)))):
            values[name] = value
            if value is None:
                if name == M1 or plc in sensor_of:  # a PLC without an alarm sensor has no M2 input
                    unknown.append(name)
            elif threshold is not None and value >= threshold:
                inputs.append(name)
        findings[plc] = Finding(inputs, unknown, values[M1], values[M2])
    return findings


class Models:
    """The model server, or the reason why it is silent."""

    def __init__(self, url: str, settings: Settings):
        self.url, self.settings = url.rstrip("/"), settings

    def ask(self, windows: list[Window], from_run_start: bool) -> Answer:
        """The scores of the last of these windows. Raises ValueError with one line that never shows the address."""
        if set.union(*(window.versions for window in windows)) != {FEATURE_VERSION}:
            raise ValueError(f"the windows have other features than version {FEATURE_VERSION}")
        try:
            # Without a session: at one window per 30 s, the server has closed the last connection anyway.
            response = requests.post(f"{self.url}/score", timeout=TIMEOUT_S, allow_redirects=False, json={
                "feature_version": FEATURE_VERSION, "from_run_start": from_run_start, "rows": [
                    {"window_start": window.start.isoformat(), "plc_id": plc, "features": features}
                    for window in windows for plc, features in window.rows.items()]})
        except (requests.RequestException, ValueError) as exc:  # the message quotes the address, so only the name
            raise ValueError(f"no answer from the model server ({type(exc).__name__})") from None
        if response.status_code != 200:
            raise ValueError(f"the model server answered with status {response.status_code}")
        try:
            answer = Answer.model_validate_json(response.content)
        except ValidationError:
            answer = None
        if not (answer and answer.window_start == windows[-1].start and answer.m1_scores.keys() == PLC_IDS
                and answer.m2_residuals.keys() >= self.settings.thresholds.m2.keys()):
            raise ValueError("the model server gave an answer that is not for this window")
        if (answer.model_versions, answer.thresholds) != (self.settings.chosen_for, self.settings.model_thresholds):
            raise ValueError(f"the thresholds in {CONFIG} belong to other models than those of the model server")
        return answer


class Database:
    def __init__(self):
        """Raises what connect() raises."""
        self.conn = connect("app_role", "APP_DB_PASSWORD")

    def lock(self) -> bool:
        """False if another process holds the lock. It ends with the connection."""
        return self.conn.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_ID,)).fetchone()[0]

    def waiting(self) -> list[tuple[str, Optional[datetime]]]:
        """(run, start of its last checked window) of every run that has windows to check."""
        # ponytail: a few index lookups per stored run and call. Thousands of runs would need a list of finished ones.
        # The rows of a window arrive together, so one PLC stands for all. max() reads only the end of the index.
        return self.conn.execute(
            "SELECT r.run_id, c.last FROM (SELECT DISTINCT run_id FROM window_features) r, LATERAL"
            " (SELECT max(window_start) AS last FROM trigger_windows t WHERE t.run_id = r.run_id) c, LATERAL"
            " (SELECT max(window_start) AS newest FROM window_features w WHERE w.run_id = r.run_id AND w.plc_id = %s"
            "  AND w.computed_online) n"
            " WHERE n.newest > coalesce(c.last, '-infinity') ORDER BY r.run_id", (min(PLC_IDS),)).fetchall()

    def windows(self, run_id: str, last: Optional[datetime]) -> list[Window]:
        """The next windows of a run after last, and before them those that a request needs as well."""
        rows = self.conn.execute(
            "SELECT window_start, plc_id, features, feature_version FROM window_features"
            " WHERE run_id = %s AND computed_online AND window_start > %s ORDER BY window_start, plc_id LIMIT %s",
            (run_id, (last or EPOCH) - (NEEDED - 1) * WINDOW, (NEEDED + BATCH) * len(PLC_IDS)),
        ).fetchall()
        return [Window(start, {plc: features for _, plc, features, _ in group}, {version for *_, version in group})
                for start, group in ((start, list(group)) for start, group in groupby(rows, lambda row: row[0]))]

    def store(self, run_id: str, window: Window, findings: dict[str, Finding], answer: Optional[Answer],
              problem: Optional[str], begin: float) -> list[str]:
        """Everything about one checked window, in one transaction. Returns what changed, as lines for the operator."""
        lines, versions = [], Jsonb(answer.model_versions) if answer else None
        with self.conn.transaction(), self.conn.cursor() as cursor:
            incidents = {plc: rest for plc, *rest in cursor.execute(
                "SELECT plc_id, incident_id, inputs, last_alert_at, quiet_windows FROM incidents"
                " WHERE run_id = %s AND status = 'open'", (run_id,))}
            for plc, finding in findings.items():
                incident, seen, last_alert, quiet = incidents.get(plc, (None, [], None, 0))
                where = f"{window.start:%Y-%m-%d %H:%M:%S} {run_id} {plc}"
                if finding.inputs:
                    if incident is None:
                        incident = cursor.execute(
                            "INSERT INTO incidents (run_id, plc_id, opened_at) VALUES (%s, %s, %s)"
                            " RETURNING incident_id", (run_id, plc, window.start)).fetchone()[0]
                        lines.append(f"{where} INCIDENT {incident} opened by {describe(finding)}")
                    elif new := set(finding.inputs) - set(seen):
                        lines.append(f"{where} incident {incident} also has {', '.join(sorted(new))}: {describe(finding)}")
                    cursor.execute(
                        "INSERT INTO alerts (run_id, plc_id, window_start, m1_score, m2_residual, incident_id, inputs,"
                        " model_versions) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                        (run_id, plc, window.start, finding.m1_score, finding.m2_residual, incident, finding.inputs,
                         versions))
                    cursor.execute(
                        "UPDATE incidents SET inputs = %s, last_alert_at = %s, quiet_windows = 0 WHERE incident_id = %s",
                        (sorted({*seen, *finding.inputs}), window.start, incident))
                elif incident is not None and not set(seen) & set(finding.unknown):
                    end = quiet + 1 == QUIET
                    cursor.execute(
                        "UPDATE incidents SET quiet_windows = %s, status = %s, closed_at = %s WHERE incident_id = %s",
                        (quiet + 1, "closed" if end else "open", last_alert + WINDOW if end else None, incident))
                    if end:
                        lines.append(f"{where} incident {incident} closed, last alert {last_alert:%H:%M:%S}")
            cursor.execute(
                "INSERT INTO trigger_windows (run_id, window_start, unknown, problem, model_versions, latency_ms)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                (run_id, window.start, [f"{plc} {name}" for plc, f in findings.items() for name in f.unknown], problem,
                 versions, (time.perf_counter() - begin) * 1000))
        return lines


def describe(finding: Finding) -> str:
    scores = [f"{name} {value:.4f}" for name, value in ((M1, finding.m1_score), (M2, finding.m2_residual))
              if value is not None]
    return ", ".join(finding.inputs) + f" ({', '.join(scores) or 'models silent'})"


class Trigger:
    def __init__(self, database: Database, models: Models):
        self.database, self.models = database, models
        self.stopping = False  # set it to stop after the current window
        self.times: list[float] = []  # ms per window, with the commit
        self.silent = 0  # windows without the models since the last answer
        self.problem: Optional[str] = None  # why the models are silent
        self.total_silent = 0

    def run(self, drain: bool = False) -> None:
        """Check closed windows until stopping is set, or with drain until none is left."""
        while not self.stopping:
            begin = time.perf_counter()
            waiting = self.database.waiting()
            for run_id, last in waiting:
                self.check_run(run_id, last, begin)
                begin = time.perf_counter()
            if not waiting:
                if drain:
                    return
                time.sleep(IDLE_S)

    def check_run(self, run_id: str, last: Optional[datetime], begin: float) -> None:
        windows = self.database.windows(run_id, last)
        for i, window in enumerate(windows):
            if self.stopping:
                return
            if last is None or window.start > last:
                self.check_window(run_id, windows[max(0, i + 1 - NEEDED):i + 1], begin)
                begin = time.perf_counter()

    def check_window(self, run_id: str, windows: list[Window], begin: float) -> None:
        """Check the last of these windows. The others are those before it."""
        answer = problem = None
        try:
            answer = self.models.ask(windows, from_run_start=len(windows) < NEEDED)
        except ValueError as exc:
            problem = str(exc)
        findings = check(windows[-1], answer, self.models.settings.thresholds)
        lines = self.database.store(run_id, windows[-1], findings, answer, problem, begin)
        self.times.append((time.perf_counter() - begin) * 1000)
        if problem and problem != self.problem:
            lines.insert(0, f"MODELS SILENT, only the static rules are checked: {problem}")
        elif answer and self.silent:
            lines.insert(0, f"the models answer again, {self.silent} windows were checked without them")
        self.problem, self.silent = problem, self.silent + 1 if problem else 0
        self.total_silent += bool(problem)
        for line in lines:
            print(line, flush=True)


def load_settings(path) -> Settings:
    """Raises OSError, ValueError and yaml.YAMLError."""
    settings = Settings.model_validate(read_yaml(path))
    if unknown := [sensor for sensor in settings.thresholds.m2 if sensor not in SENSOR_COLUMNS]:
        raise ValueError(f"unknown sensor {', '.join(unknown)}")
    return settings


def main(argv=None) -> None:
    try:
        run(argv)
    except KeyboardInterrupt:  # during the start; later see run_until_stopped()
        print("interrupted", file=sys.stderr)
        sys.exit(130)


def run(argv) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ingestion.trigger", description="Check every closed window, write alerts and incidents.")
    parser.add_argument("--models", default="http://127.0.0.1:8020", help="address of the model server")
    parser.add_argument("--config", default=CONFIG, help="YAML file with the common thresholds")
    parser.add_argument("--drain", action="store_true",
                        help="check all closed windows and exit; without it, run until Ctrl-C")
    args = parser.parse_args(argv)

    def fail(message: str, exc: Exception) -> None:
        parser.exit(2, f"error: {message}: {' '.join(str(exc).split())}\n")

    try:
        settings = load_settings(args.config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        fail(f"cannot read the thresholds in {args.config}", exc)
    try:
        database = Database()
    except KeyError as exc:
        fail("an environment variable is not set", exc)
    except psycopg.Error as exc:
        fail("cannot reach the database", exc)

    trigger = Trigger(database, Models(args.models, settings))
    with closing(database.conn):
        try:
            if not database.lock():
                parser.exit(2, "error: another trigger process is already running on this database\n")
            run_until_stopped(trigger, args.drain)
        except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn):
            parser.exit(2, f"error: the database is older than the trigger. Run once: {SCHEMA_COMMAND}\n")
        except psycopg.Error as exc:
            fail("the database failed", exc)

    print(f"{len(trigger.times)} windows checked, {trigger.total_silent} of them without the models" + (
        f", median {median(trigger.times):.1f} ms, longest {max(trigger.times):.1f} ms" if trigger.times else ""))


if __name__ == "__main__":
    main()
