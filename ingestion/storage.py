"""Everything ingestion reads from and writes to TimescaleDB.

It connects as app_role, which cannot read the ground truth.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Iterable

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from common.reference import Reference
from common.schemas import MODBUS_STREAM, TELEMETRY_STREAM
from features.windows import FEATURE_VERSION, WINDOW, Event, Row, event_key
from ingestion.validator import MODELS
from ingestion.windows import RunWindows

LOCK_ID = 20261214  # advisory lock of the ingestion service, any fixed number
TABLES = {TELEMETRY_STREAM: "telemetry_raw", MODBUS_STREAM: "modbus_raw"}
COLUMNS = {stream: [field.alias or name for name, field in model.model_fields.items()]
           for stream, model in MODELS.items()}
KEYS = {TELEMETRY_STREAM: ("stage, seq", "%s::text[], %s::bigint[]"), MODBUS_STREAM: ("txn_id", "%s::text[]")}
# The state between windows depends only on the newest event of each of these kinds (features/windows.py).
KINDS = {TELEMETRY_STREAM: "stage", MODBUS_STREAM: "src_ip, dst_plc, register, function_code, status"}
IDS = {TELEMETRY_STREAM: "seq", MODBUS_STREAM: 'txn_id COLLATE "C"'}  # byte order, as Python compares


def connect(role: str, password_variable: str) -> psycopg.Connection:
    """Raises KeyError for a missing variable and psycopg.Error."""
    for name in ("TIMESCALE_HOST", "TIMESCALE_PORT", "POSTGRES_DB"):
        if "@" in os.environ.get(name, ""):  # an address with a password, which the message of the library would quote
            raise psycopg.OperationalError(f"{name} holds a whole address")
    return psycopg.connect(
        host=os.environ.get("TIMESCALE_HOST", "localhost"), port=os.environ.get("TIMESCALE_PORT", "5432"),
        dbname=os.environ["POSTGRES_DB"], user=role, password=os.environ[password_variable],
        connect_timeout=5, autocommit=True, options="-c timezone=UTC",
    )


class Database:
    def __init__(self):
        """Raises what connect() raises."""
        self.conn = connect("app_role", "APP_DB_PASSWORD")

    def lock(self) -> bool:
        """False if another process holds the lock. It ends with the connection."""
        return self.conn.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_ID,)).fetchone()[0]

    def check(self) -> None:
        """Raises psycopg.Error if the connection is gone, and the lock with it."""
        self.conn.execute("SELECT 1")

    def load_run(self, run_id: str, reference: Reference) -> RunWindows:
        """The windows of a run as they were after the last commit."""
        run = RunWindows(reference)
        telemetry, modbus, last_end = self.conn.execute(
            "SELECT (SELECT max(ts) FROM telemetry_raw WHERE run_id = %(run)s),"
            " (SELECT max(ts) FROM modbus_raw WHERE run_id = %(run)s),"
            " (SELECT max(window_end) FROM window_features WHERE run_id = %(run)s AND computed_online)",
            {"run": run_id}).fetchone()
        if telemetry or modbus:
            run.resume(max(ts for ts in (telemetry, modbus) if ts), last_end)
            for stream in TABLES:
                for event in self._events(stream, run_id, run.closed_until):
                    run.put(event)
        return run

    def _events(self, stream: str, run_id: str, closed: datetime) -> list[Event]:
        """All stored events of the open windows, and of the closed ones those that the state needs."""
        table, columns, kind = TABLES[stream], ", ".join(COLUMNS[stream]), KINDS[stream]
        with self.conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                f"(SELECT DISTINCT ON ({kind}) {columns} FROM {table} WHERE run_id = %(run)s AND ts < %(closed)s"
                f" ORDER BY {kind}, ts DESC, {IDS[stream]} DESC)"
                f" UNION ALL SELECT {columns} FROM {table} WHERE run_id = %(run)s AND ts >= %(closed)s",
                {"run": run_id, "closed": closed})
            return [MODELS[stream].model_validate(row) for row in cursor]

    def known(self, stream: str, keys: list[tuple]) -> dict[tuple, Event]:
        """The stored events that have one of these keys (run_id, *event key).

        The primary keys alone cannot tell: a hypertable needs ts in them, so
        they accept a second event with the same key and another ts.
        """
        if not keys:
            return {}
        columns, types = KEYS[stream]
        with self.conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                f"SELECT run_id, {', '.join(COLUMNS[stream])} FROM {TABLES[stream]}"
                f" WHERE (run_id, {columns}) IN (SELECT * FROM unnest(%s::text[], {types}))",
                [list(column) for column in zip(*keys)])
            events = [(row.pop("run_id"), MODELS[stream].model_validate(row)) for row in cursor]
        return {(run_id, *event_key(event)): event for run_id, event in events}

    def quarantined(self, times: list[datetime]) -> set[tuple]:
        """(stream, payload, run_id, received_at) of the quarantine rows received at these times."""
        return set(self.conn.execute(
            "SELECT stream, payload, run_id, received_at FROM quarantine WHERE received_at = ANY(%s)", (times,))
        ) if times else set()

    def store(self, events: Iterable[tuple[str, str, Event, bool]], quarantine: list[tuple],
              rows: list[tuple[str, Row]]) -> tuple[dict, int]:
        """Store one batch in one transaction.

        events: (stream, run_id, event, is_late); quarantine: (stream, payload, run_id, received_at, reason);
        rows: (run_id, row). Returns how many rows were new: {(stream, is_late): n} and the number of window rows.
        """
        groups: dict = {}
        for stream, run_id, event, late in events:
            values = (*event.model_dump(mode="json", by_alias=True).values(), run_id, late)
            groups.setdefault((stream, late), []).append(values)
        new = {}
        with self.conn.transaction(), self.conn.cursor() as cursor:
            for (stream, late), values in groups.items():
                columns = COLUMNS[stream]
                cursor.executemany(
                    f"INSERT INTO {TABLES[stream]} ({', '.join(columns)}, run_id, is_late)"
                    f" VALUES ({', '.join(['%s'] * (len(columns) + 2))}) ON CONFLICT DO NOTHING", values)
                new[stream, late] = cursor.rowcount
            if quarantine:
                cursor.executemany(
                    "INSERT INTO quarantine (stream, payload, run_id, received_at, reason)"
                    " VALUES (%s, %s, %s, %s, %s)", [(s, Jsonb(payload), *rest) for s, payload, *rest in quarantine])
            written = 0
            if rows:
                cursor.executemany(
                    "INSERT INTO window_features"
                    " (window_start, window_end, plc_id, run_id, feature_version, features, computed_online)"
                    " VALUES (%s, %s, %s, %s, %s, %s, true) ON CONFLICT DO NOTHING",
                    [(row.start, row.start + WINDOW, row.plc_id, run_id, FEATURE_VERSION, Jsonb(row.features))
                     for run_id, row in rows])
                written = cursor.rowcount
        return new, written
