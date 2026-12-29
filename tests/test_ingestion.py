"""Tests for ingestion (Milestone 2, week 4). The ones that use `stack` need the Docker services."""

from __future__ import annotations

import heapq
import json
import os
import random
import signal
import subprocess
import sys
import time
import uuid
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta

import psycopg
import pytest
import redis

from common.reference import load_reference
from common.schemas import MODBUS_STREAM, TELEMETRY_STREAM, FunctionCode, ModbusEvent, ModbusStatus
from features.windows import build_rows, event_key, window_start
from ingestion.__main__ import main
from ingestion.pipeline import GROUP, STREAMS, Pipeline, Reader
from ingestion.storage import LOCK_ID, Database
from ingestion.validator import MAX_EVENT, payload, validate
from ingestion.windows import RunWindows
from simulator.run import Simulation, play, simulate, to_json
from simulator.traffic import Command
from tests.test_attacks import database, skip_or_fail  # noqa: F401  (database is a fixture)
from tests.test_features import DOSING_RATE, LEVEL_STOP, OPERATOR, STRANGER, T0, at, command, dosing
from tests.test_simulator import CONFIG, config

REFERENCE = load_reference(CONFIG)
TELEMETRY = json.loads(to_json(dosing(5)))
MODBUS = json.loads(to_json(command(5, value=60)))
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


@pytest.fixture(autouse=True)
def signal_handlers():
    """main() changes them. Without that, SIGTERM would end the whole test run, so both start as Ctrl-C."""
    old = [signal.signal(number, signal.default_int_handler) for number in STOP_SIGNALS]
    yield
    for number, handler in zip(STOP_SIGNALS, old):
        signal.signal(number, handler)


# Validator

def entry(event, run_id=b"run") -> dict[bytes, bytes]:
    return {b"run_id": run_id, b"event": event if isinstance(event, bytes) else json.dumps(event).encode()}


POISON = [  # (stream, fields, part of the reason)
    (TELEMETRY_STREAM, {b"event": b"{}"}, "missing field run_id"),
    (TELEMETRY_STREAM, {b"run_id": b"run"}, "missing field event"),
    (TELEMETRY_STREAM, {b"x\xff": b"\x00"}, "missing field run_id"),
    (TELEMETRY_STREAM, entry(TELEMETRY, b""), "run_id"),
    (TELEMETRY_STREAM, entry(TELEMETRY, b"a\xff"), "run_id"),
    (TELEMETRY_STREAM, entry(TELEMETRY, b"a\x00"), "run_id"),
    (TELEMETRY_STREAM, entry(TELEMETRY, b"r" * 10_000), "run_id"),
    (TELEMETRY_STREAM, entry(b""), "Invalid JSON"),
    (TELEMETRY_STREAM, entry(b"\xff\xfe{}"), "Invalid JSON"),
    (TELEMETRY_STREAM, entry(b"{" + b"\x00" * 9), "Invalid JSON"),
    (TELEMETRY_STREAM, entry(b"[" * 4000), "recursion limit"),
    (TELEMETRY_STREAM, entry(b" " * 5_000_000), "longer than"),
    (TELEMETRY_STREAM, entry(b"null"), "event: Input should be an object"),
    (TELEMETRY_STREAM, entry({**TELEMETRY, "seq": "55"}), "seq"),
    (TELEMETRY_STREAM, entry({**TELEMETRY, "seq": 2**63}), "seq"),
    (TELEMETRY_STREAM, entry({**TELEMETRY, "seq": 1.0}), "seq"),
    (TELEMETRY_STREAM, entry({**TELEMETRY, "ph": float("nan")}), "ph"),
    (TELEMETRY_STREAM, entry({**TELEMETRY, "ph": "7.2"}), "ph"),
    (TELEMETRY_STREAM, entry({**TELEMETRY, "ts": "0001-01-01T00:00:00+14:00"}), "out of range"),
    (TELEMETRY_STREAM, entry({**TELEMETRY, "ts": "9999-12-31T23:59:59-14:00"}), "out of range"),
    (TELEMETRY_STREAM, entry({**TELEMETRY, "ts": "1971-01-01T00:00:00+14:00"}), "out of range"),  # 1970 in UTC
    (TELEMETRY_STREAM, entry({**TELEMETRY, "ts": "9998-12-31T23:59:59-14:00"}), "out of range"),  # 9999 in UTC
    (TELEMETRY_STREAM, entry({**TELEMETRY, "ts": "2026-12-01T08:00:00"}), "timezone"),
    (TELEMETRY_STREAM, entry({**TELEMETRY, "x\x00" * 300: 1}), "Extra inputs"),
    (TELEMETRY_STREAM, entry(MODBUS), "Field required"),
    (MODBUS_STREAM, entry({**MODBUS, "label": "command_flood"}), "Extra inputs"),
    (MODBUS_STREAM, entry({**MODBUS, "txn_id": "a\x00b"}), "txn_id"),
    (MODBUS_STREAM, entry({**MODBUS, "txn_id": "x" * 65}), "txn_id"),
    (MODBUS_STREAM, entry(json.dumps(MODBUS).replace("ok", "\\ud800").encode()), "Invalid JSON"),
    (MODBUS_STREAM, entry({**MODBUS, "value": "60"}), "value"),
    (MODBUS_STREAM, entry({**MODBUS, "value": None}), "must carry a value"),
    (MODBUS_STREAM, entry({**MODBUS, "dst_plc": "\x00" * 500}), "unknown PLC"),
]


def test_valid_entries_become_typed_events():
    assert validate(TELEMETRY_STREAM, entry(TELEMETRY)) == dosing(5)
    assert validate(MODBUS_STREAM, entry(MODBUS, "rulare ă 1".encode())) == command(5, value=60)


@pytest.mark.parametrize("stream, fields, part", POISON)
def test_poison_entries_get_a_short_reason_and_a_payload_that_can_be_stored(stream, fields, part):
    reason, kept = validate(stream, fields), payload(fields)
    assert isinstance(reason, str) and len(reason) <= 200 and len(kept) <= MAX_EVENT
    assert part in reason and "\0" not in (reason + kept).encode().decode()


def test_quarantine_keeps_the_payload_up_to_the_limit():
    assert payload(entry(b"x" * MAX_EVENT)) == payload(entry(b"x" * 9000)) == "x" * MAX_EVENT


# Event-time windows

def feed(*events) -> tuple[RunWindows, list, list]:
    """The run, for every event the clock error or whether it is late, and the rows."""
    run, results, rows = RunWindows(REFERENCE), [], []
    for event in events:
        results.append(run.clock_error(event) or run.add(event))
        rows += run.close()
    return run, results, rows


def starts(rows) -> list[datetime]:
    return [row.start for row in rows if row.plc_id == "PLC-2"]


def test_a_window_closes_at_the_first_event_5_s_after_its_end():
    run, _, rows = feed(command(1), command(34.999), command(29))
    assert rows == []
    assert run.add(command(35)) is False
    rows = run.close()
    assert starts(rows) == [T0]
    assert rows[1].features["reads"] == 2  # those at 1 s and 29 s
    assert run.close() == []
    assert starts(run.close(everything=True)) == [at(30)]


def test_a_late_event_changes_no_closed_window_but_the_state_of_the_open_ones():
    run, late, rows = feed(command(1), command(36), command(20, value=70), command(10, value=60))
    assert late == [False, False, True, True]
    assert starts(rows) == [T0] and rows[1].features["sp_dosing_rate_sp"] == 55
    row = run.close(everything=True)[1].features
    assert (row["sp_dosing_rate_sp"], row["writes_single"], row["reads"]) == (70, 0, 1)


def test_an_event_at_the_end_of_the_closed_window_is_not_late():
    run, late, _ = feed(command(1), command(36), command(30))
    assert late == [False] * 3 and run.close(everything=True)[1].features["reads"] == 2


def test_the_first_window_is_the_one_of_the_earliest_event():
    _, late, rows = feed(command(62), command(58), command(59), command(95))  # out of order across a border
    assert not any(late) and starts(rows) == [at(30), at(60)]
    _, _, rows = feed(command(3600), command(3636))
    assert starts(rows) == [at(3600)]  # nothing before the first event


@pytest.mark.parametrize("times", [(1, 130), (1, 64, 130)])
def test_silent_windows_get_rows(times):
    _, _, rows = feed(*(command(s) for s in times))
    assert starts(rows) == [at(0), at(30), at(60), at(90)]
    assert [row.features["reads"] for row in rows if row.plc_id == "PLC-2"] == [1, 0, len(times) - 2, 0]


def test_the_clock_guard_rejects_events_more_than_5_minutes_away():
    run, results, rows = feed(*map(command, (0, 300.001, -300.001, 300, 0, -0.001)))
    assert results == [False, "ts: more than 5 minutes ahead of the newest event of the run",
                       "ts: more than 5 minutes behind the newest event of the run", False, True,
                       "ts: more than 5 minutes behind the newest event of the run"]
    assert len(starts(rows)) == 9 and run.latest == at(300)


# Reading and merging the streams, with stand-ins for Redis and the database

class FakeStreams:
    """The stream commands of Redis that ingestion uses, for one consumer."""

    def __init__(self, entries=()):
        self.log = {stream: [] for stream in STREAMS}
        self.next = dict.fromkeys(STREAMS, 0)  # how many entries of each stream were delivered
        self.pending = {stream: {} for stream in STREAMS}
        for stream, id_, fields in entries:
            self.log[stream].append((id_, fields))

    def xgroup_create(self, *args, **kwargs):
        pass

    def xreadgroup(self, group, consumer, streams, count, block):
        reply = []
        for stream, cursor in streams.items():
            if cursor == ">":
                entries = self.log[stream][self.next[stream]:][:count]
                self.next[stream] += len(entries)
                self.pending[stream].update(entries)
                if not entries:
                    continue
            else:
                entries = [item for item in self.pending[stream].items() if order(item[0]) > order(cursor)][:count]
            reply.append([stream.encode(), entries])
        return reply

    def xack(self, stream, group, *ids):
        for id_ in ids:
            del self.pending[stream][id_]


def order(id_) -> tuple[int, ...]:
    return tuple(int(part) for part in (id_.encode() if isinstance(id_, str) else id_).split(b"-"))


class FakeDatabase:
    def __init__(self):
        self.events, self.late, self.quarantine, self.rows = {}, Counter(), [], defaultdict(list)

    def load_run(self, run_id, reference):
        return RunWindows(reference)

    def known(self, stream, keys):
        return {key: self.events[key] for key in keys if key in self.events}

    def quarantined(self, times):
        return set()

    def store(self, events, quarantine, rows):
        new = Counter()
        for stream, run_id, event, late in events:
            assert (run_id, *event_key(event)) not in self.events
            self.events[(run_id, *event_key(event))] = event
            self.late[run_id] += late
            new[stream, late] += 1
        self.quarantine += quarantine
        for run_id, row in rows:
            self.rows[run_id].append(row)
        return new, len(rows)


def entries_of(*runs) -> list[tuple]:
    """(stream, Redis id, fields) for the events of simulated runs, given as (run, run id), that start together.

    The simulated arrival, counted from the start of the run, is the Redis time.
    """
    arrivals = []
    for run, run_id in runs:
        begin = window_start(min(arrival for arrival, _ in run.telemetry + run.modbus))
        for stream, items in ((TELEMETRY_STREAM, run.telemetry), (MODBUS_STREAM, run.modbus)):
            arrivals += [((T0 + (arrival - begin)).timestamp(), stream, event, run_id) for arrival, event in items]
    entries, last = [], dict.fromkeys(STREAMS, (0, -1))
    for arrival, stream, event, run_id in sorted(arrivals, key=lambda item: item[0]):
        ms = int(arrival * 1000)
        last[stream] = (ms, last[stream][1] + 1 if last[stream][0] == ms else 0)
        entries.append((stream, b"%d-%d" % last[stream], entry(to_json(event).encode(), run_id.encode())))
    return entries


def test_entries_leave_in_the_order_of_their_ids_across_both_streams():
    def read(client, count):
        reader, ids = Reader(client, count), []
        while batch := reader.next_batch():
            ids += [e.id for e in batch]
        return ids

    fields = entry(b"{}")
    modbus = [(MODBUS_STREAM, b"%d-0" % (2 * i), fields) for i in range(1, 40)]
    telemetry = [(TELEMETRY_STREAM, id_, fields) for id_ in (b"3-0", b"9-0", b"9-1", b"10-0", b"77-0", b"99-0")]
    expected = sorted((e[1] for e in modbus + telemetry), key=order)
    for count in (1, 2, 7, 1000):
        ids = read(FakeStreams(modbus + telemetry), count)
        assert [order(i)[0] for i in ids] == [order(i)[0] for i in expected]


def test_no_entry_passes_an_empty_buffer_before_the_other_stream_was_read_again():
    client = FakeStreams([(MODBUS_STREAM, b"5-0", entry(MODBUS))])
    read = client.xreadgroup

    def one_arrives_after_the_first_read(*args, **kwargs):
        reply = read(*args, **kwargs)
        if not client.log[TELEMETRY_STREAM]:
            client.log[TELEMETRY_STREAM].append((b"4-0", entry(TELEMETRY)))
        return reply

    client.xreadgroup = one_arrives_after_the_first_read
    reader = Reader(client)
    assert [e.id for e in reader.next_batch() + reader.next_batch()] == [b"4-0", b"5-0"]


def test_within_one_millisecond_the_event_time_decides():
    client = FakeStreams([
        (TELEMETRY_STREAM, b"7-0", entry(to_json(dosing(0)).encode())),
        (TELEMETRY_STREAM, b"7-1", entry(to_json(dosing(40)).encode())),
        (MODBUS_STREAM, b"7-0", entry(to_json(command(20)).encode())),
    ])
    reader = Reader(client)
    assert [e.result.ts for e in reader.next_batch() + reader.next_batch()] == [at(0), at(20), at(40)]


def ingest(entries, count) -> tuple[FakeDatabase, Pipeline]:
    database, client = FakeDatabase(), FakeStreams(entries)
    pipeline = Pipeline(client, database, REFERENCE, count)
    pipeline.run(drain=True)
    assert not any(client.pending.values())  # everything is acknowledged in the end
    return database, pipeline


def test_the_result_does_not_depend_on_the_batch_size():
    noisy = {"jitter_s": 20, "loss": 0.02, "duplicate": 0.02}
    entries = entries_of((simulate(config(seed=41, duration="5m", imperfections=noisy)), "run"))
    (one, pipeline), *others = [ingest(entries, count) for count in (1, 7, 100, 100_000)]
    assert one.late["run"] > 50 and len(starts(one.rows["run"])) == 10
    for other, _ in others:
        assert (other.events, other.late, other.rows) == (one.events, one.late, one.rows)
    for stream in STREAMS:
        copies = Counter(e[2][b"event"] for e in entries if e[0] == stream)
        totals = pipeline.totals[stream]
        assert (totals["received"], totals["stored"]) == (sum(copies.values()), len(copies))
    assert sum(totals["late"] for totals in pipeline.totals.values()) == one.late["run"]


def test_runs_in_the_same_streams_do_not_mix():
    noisy = {"jitter_s": 20, "loss": 0.02, "duplicate": 0.02}
    first, other = (simulate(config(seed=seed, start=start, duration="5m", imperfections=noisy))
                    for seed, start in ((41, "2026-12-01T08:00:00Z"), (42, "2026-12-08T09:00:00Z")))
    runs = [(first, "a"), (first, "b"), (other, "c")]  # a and b have the same keys
    together, _ = ingest(entries_of(*runs), 100)
    assert together.quarantine == []
    for run, run_id in runs:
        alone, _ = ingest(entries_of((run, run_id)), 100)
        assert together.rows[run_id] == alone.rows[run_id] and together.late[run_id] == alone.late[run_id] > 0
        assert {k: e for k, e in together.events.items() if k[0] == run_id} == alone.events


@pytest.mark.parametrize("count", [1, 100])
def test_a_copy_is_a_duplicate_and_a_used_key_with_other_content_ends_in_quarantine(count):
    events = [
        command(1, value=60, txn="a"), command(1, value=60, txn="a"), command(2, value=99, txn="a"),
        dosing(5), dosing(5), dosing(5, chlorine=0.9), command(40), command(1, value=60, txn="a"),
        command(1, value=98, txn="a"), command(50, value=97, txn="a"), command(9999, txn="a"), command(70),
    ]
    entries = [(TELEMETRY_STREAM if hasattr(event, "seq") else MODBUS_STREAM, b"%d-0" % i,
                entry(to_json(event).encode())) for i, event in enumerate(events, 1)]
    database, pipeline = ingest(entries, count)
    assert list(database.events.values()) == [events[i] for i in (0, 3, 6, 11)]
    assert Counter(row[-1] for row in database.quarantine) == {
        "txn_id: already used by an event with other content": 4,
        "seq: already used by an event with other content": 1}
    rows = [row.features for row in database.rows["run"] if row.plc_id == "PLC-2"]
    assert [row["sp_dosing_rate_sp"] for row in rows] == [60, 60, 60]
    assert [row["readings"] for row in rows] == [1, 0, 0]
    assert pipeline.totals[MODBUS_STREAM] == {"received": 9, "stored": 3, "late": 0, "quarantined": 4}  # 2 copies


def test_publishing_a_run_twice_only_gives_duplicates():
    entries = entries_of((simulate(config(seed=41, duration="10m")), "run"))
    again = [(stream, b"%d-0" % (10**13 + i), fields) for i, (stream, _, fields) in enumerate(entries)]
    once, _ = ingest(entries, 100)
    twice, _ = ingest(entries + again, 100)
    assert twice.quarantine == [] and (twice.events, twice.rows) == (once.events, once.rows)


def test_online_and_offline_features_are_equal_without_late_events():
    run = simulate(config(seed=41, duration="1h"))
    database, _ = ingest(entries_of((run, "run")), 100)
    assert database.late["run"] == 0
    assert database.rows["run"] == build_rows(REFERENCE, [e for _, e in run.telemetry + run.modbus])


# With Redis and TimescaleDB

def test_a_successful_run_does_not_print_the_redis_url(monkeypatch, capsys):
    class Client(FakeStreams):
        def ping(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    class Storage(FakeDatabase):
        conn = open(os.devnull)  # only needs a close()

        def lock(self):
            return True

    monkeypatch.setattr(redis.Redis, "from_url", lambda url, **kwargs: Client([(MODBUS_STREAM, b"1-0", entry(MODBUS))]))
    monkeypatch.setattr("ingestion.__main__.Database", Storage)
    main(["--redis", "redis://:hunter2@localhost:6379/0", "--config", str(CONFIG), "--drain"])
    output = "".join(capsys.readouterr())
    assert "1 stored" in output and "hunter2" not in output


@pytest.fixture
def stack(database):  # noqa: F811
    """(client of Redis db 15, its URL, admin connection, prefix for run ids). Removes everything afterwards."""
    url = f"redis://localhost:{os.environ.get('REDIS_PORT', '6379')}/15"
    client = redis.Redis.from_url(url)
    try:
        client.ping()
    except redis.ConnectionError:
        skip_or_fail("no Redis reachable")
    with client, database() as admin:
        if not admin.execute("SELECT pg_try_advisory_xact_lock(%s)", (LOCK_ID,)).fetchone()[0]:
            skip_or_fail("an ingestion process is running on this database")
        prefix = f"test-{uuid.uuid4().hex[:12]}-"
        last_id = admin.execute("SELECT coalesce(max(id), 0) FROM quarantine").fetchone()[0]
        client.delete(*STREAMS)
        try:
            yield client, url, admin, prefix
        finally:
            client.delete(*STREAMS)
            admin.execute("DELETE FROM quarantine WHERE id > %s", (last_id,))  # some have no run id
            for table in ("telemetry_raw", "modbus_raw", "window_features"):
                admin.execute(f"DELETE FROM {table} WHERE starts_with(run_id, %s)", (prefix,))


def publish(client, entries) -> None:
    pipe = client.pipeline()
    for stream, id_, fields in entries:
        pipe.xadd(stream, fields, id=id_)
    pipe.execute()


def stored(admin, run_id) -> dict[str, list[tuple]]:
    """Everything stored for a run, except the run id and the time of storage."""
    return {
        table: admin.execute(f"SELECT {columns} FROM {table} WHERE run_id = %s ORDER BY {key}", (run_id,)).fetchall()
        for table, columns, key in (
            ("telemetry_raw", "ts, seq, stage, plc_id, tank_level_m, inflow_lps, outflow_lps, pump_on, chlorine_mg_l,"
                              " ph, pressure_bar, schema_version, is_late", "stage, seq, ts"),
            ("modbus_raw", "ts, txn_id, src_ip, dst_plc, function_code, register, value, status, schema_version,"
                           " is_late", "txn_id, ts"),
            ("window_features", "window_start, window_end, plc_id, feature_version, features, computed_online",
             "window_start, plc_id"),
            ("quarantine", "stream, payload, reason, received_at", "received_at, stream"),
        )}


def test_stored_events_match_what_was_published(stack, capsys):
    client, url, admin, prefix = stack
    noisy = {"jitter_s": 20, "loss": 0.05, "duplicate": 0.03}
    play(Simulation(config(seed=41, duration="20m", imperfections=noisy), run_id=prefix + "a"), client=client)
    main(["--redis", url, "--config", str(CONFIG), "--drain"])

    # The same decisions, taken again from the streams with a separate, simple implementation.
    arrived = [[(int(id_.split(b"-")[0]), validate(stream, fields).ts, stream, validate(stream, fields))
                for id_, fields in client.xrange(stream)] for stream in STREAMS]
    entries = list(heapq.merge(*arrived, key=lambda e: e[:3]))
    seen, newest = {}, T0
    for _, ts, stream, event in entries:
        newest = max(newest, ts)
        seen.setdefault((stream, *event_key(event)), (event, ts < window_start(newest - timedelta(seconds=5))))
    copies = len(entries) - len(seen)
    late = sum(is_late for _, is_late in seen.values())
    assert copies > 50 and late > 100

    rows = stored(admin, prefix + "a")
    assert len(rows["telemetry_raw"]) + len(rows["modbus_raw"]) == len(seen)
    for ts, seq, stage, _, level, _, _, _, chlorine, *_, is_late in rows["telemetry_raw"]:
        event, expected_late = seen[TELEMETRY_STREAM, stage, seq]
        assert (ts, level, chlorine, is_late) == (event.ts, event.tank_level_m, event.chlorine_mg_l, expected_late)
    for ts, txn_id, src_ip, plc, code, register, value, *_, is_late in rows["modbus_raw"]:
        event, expected_late = seen[MODBUS_STREAM, txn_id]
        assert (ts, src_ip, plc, code, register, value, is_late) == (
            event.ts, event.src_ip, event.dst_plc, event.function_code, event.register_address, event.value,
            expected_late)
    assert rows["quarantine"] == []

    # Every window has a row per PLC, and it counts the events that were on time.
    windows = {(start, plc): features for start, _, plc, _, features, _ in rows["window_features"]}
    assert len(windows) == 40 * 3
    on_time = Counter((window_start(e.ts), e.plc_id if hasattr(e, "plc_id") else e.dst_plc, hasattr(e, "plc_id"))
                      for e, is_late in seen.values() if not is_late)
    for (start, plc), f in windows.items():
        assert f["readings"] == on_time[start, plc, True]
        assert f["reads"] + f["writes_single"] + f["writes_multiple"] == on_time[start, plc, False]

    out = capsys.readouterr().out
    received = [client.xlen(stream) for stream in STREAMS]
    assert f"telemetry.raw: {received[0]} received, {len(rows['telemetry_raw'])} stored" in out
    assert f"modbus.raw: {received[1]} received, {len(rows['modbus_raw'])} stored" in out
    assert "120 window rows written" in out


READ, WRITE = FunctionCode.READ_HOLDING_REGISTERS, FunctionCode.WRITE_SINGLE_REGISTER
AWKWARD_COMMANDS = [  # what a restart must not forget: each differs from an earlier one in a single column
    Command(100, "ok", OPERATOR, "PLC-2", WRITE, DOSING_RATE, 70),
    Command(130, "rejected", OPERATOR, "PLC-2", WRITE, DOSING_RATE, 500),
    Command(150, "source-1", OPERATOR, "PLC-1", WRITE, LEVEL_STOP, 395),
    Command(160, "source-2", STRANGER, "PLC-1", WRITE, LEVEL_STOP, 405),
    Command(200, "write", OPERATOR, "PLC-3", WRITE, 40022, 215),
    Command(210, "read", OPERATOR, "PLC-3", READ, 40022),
    Command(220, "plc-1", STRANGER, "PLC-1", READ, 40099),
    Command(225, "plc-3", STRANGER, "PLC-3", READ, 40099),
    Command(230, "register", STRANGER, "PLC-3", READ, 40098),
]


def awkward_entries(*run_ids: str) -> list[tuple]:
    """10 minutes with late events, copies, a telemetry gap, poison, wrong clocks and used keys, once for each id."""
    noisy = {"jitter_s": 20, "loss": 0.02, "duplicate": 0.03}
    writes = {"traffic__operator_writes_per_hour_day": 120}
    run = simulate(config(seed=43, duration="10m", imperfections=noisy, **writes), AWKWARD_COMMANDS)
    assert {c.txn_id for c in AWKWARD_COMMANDS} <= {e.txn_id for _, e in run.modbus}  # none is lost
    run.telemetry = [(arrival, e) for arrival, e in run.telemetry if not at(300) <= e.ts < at(400)]
    rng = random.Random(42)
    for events in (run.telemetry, run.modbus):
        originals = list(events)
        for i in rng.sample(range(50, len(events)), 40):
            arrival, event = events[i]
            if rng.random() < 0.6:
                event = event.model_copy(update={
                    "ts": event.ts + timedelta(minutes=rng.choice([6, 65, -11, -600]))})
            else:
                event = originals[i - 40][1]
                event = event.model_copy(update={"status": ModbusStatus.EXCEPTION} if isinstance(event, ModbusEvent)
                                         else {"pump_on": not event.pump_on})
            events[i] = arrival, event
    entries = entries_of(*((run, run_id) for run_id in run_ids))
    for i in rng.sample(range(100, len(entries) // len(run_ids)), 20):
        for j in range(i * len(run_ids), (i + 1) * len(run_ids)):
            entries[j] = (*entries[j][:2], {**entries[j][2], b"event": b"{"})
    return entries


class Crash(Exception):
    pass


def test_crashes_at_any_point_leave_the_same_rows_as_an_uninterrupted_run(stack):
    client, url, admin, prefix = stack
    publish(client, awkward_entries(prefix + "a"))
    main(["--redis", url, "--config", str(CONFIG), "--drain"])
    expected = stored(admin, prefix + "a")
    assert len(expected["window_features"]) == 60
    assert sum(row[-1] for row in expected["modbus_raw"]) > 50  # late
    reasons = Counter(row[2] for row in expected["quarantine"])
    assert len(reasons) == 5 and min(reasons.values()) >= 5, reasons  # JSON, ahead, behind, seq and txn_id

    client.delete(*STREAMS)
    publish(client, awkward_entries(prefix + "b"))
    crashes = 0
    while True:
        db = Database()
        pipeline = Pipeline(client, db, REFERENCE, count=40)
        step = [0]

        def crash_soon(call, before):
            def wrapped(*args):
                step[0] += 1
                if before and step[0] > 6:
                    raise Crash
                result = call(*args)
                if not before and step[0] > 6:
                    raise Crash
                return result
            return wrapped

        # In turn: before the commit, after the commit but before any acknowledgement, between the two of them.
        if crashes % 3 == 2:
            pipeline.client = type("Client", (), {"xack": staticmethod(crash_soon(client.xack, False))})
        else:
            db.store = crash_soon(db.store, crashes % 3 == 0)
        try:
            pipeline.run(drain=True)
            break
        except Crash:
            crashes += 1
        finally:
            db.conn.close()
    assert crashes > 5
    assert stored(admin, prefix + "b") == expected
    assert [client.xpending(stream, GROUP)["pending"] for stream in STREAMS] == [0, 0]


def test_a_run_is_loaded_with_the_state_it_had(stack):
    def state(run: RunWindows) -> tuple:
        b = run.builder
        return (run.latest, run.closed_until, run.started, sorted(run.open, key=lambda e: (e.ts, str(event_key(e)))),
                b.setpoints, b.latest, b.last_write, b.seen)

    client, _, _, prefix = stack
    publish(client, awkward_entries(prefix + "a", prefix + "b"))
    db = Database()
    with closing(db.conn):
        pipeline = Pipeline(client, db, REFERENCE, count=40)
        while batch := pipeline.reader.next_batch():
            pipeline.process(batch)
            for run_id, run in pipeline.runs.items():
                assert state(db.load_run(run_id, REFERENCE)) == state(run)
    assert len(pipeline.runs) == 2


def test_a_killed_process_is_continued_by_the_next_one(stack):
    client, url, admin, prefix = stack
    publish(client, awkward_entries(prefix + "a"))
    main(["--redis", url, "--config", str(CONFIG), "--drain"])
    client.delete(*STREAMS)

    entries = awkward_entries(prefix + "b")
    publish(client, entries[:700])
    process = subprocess.Popen([sys.executable, "-m", "ingestion", "--redis", url], cwd=CONFIG.parents[1])
    try:
        deadline = time.monotonic() + 20
        while not stored(admin, prefix + "b")["window_features"]:
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        process.send_signal(signal.SIGKILL)
        process.wait()
    publish(client, entries[700:])
    while not admin.execute("SELECT pg_try_advisory_xact_lock(%s)", (LOCK_ID,)).fetchone()[0]:
        assert time.monotonic() < deadline  # until the server notices that the process is gone
        time.sleep(0.01)
    main(["--redis", url, "--config", str(CONFIG), "--drain"])
    assert stored(admin, prefix + "b") == stored(admin, prefix + "a")


def test_a_drain_finishes_the_windows_that_a_stopped_process_left_open(stack):
    client, url, admin, prefix = stack
    publish(client, awkward_entries(prefix + "a"))
    db = Database()
    with db.conn:
        pipeline = Pipeline(client, db, REFERENCE)
        while batch := pipeline.reader.next_batch():
            pipeline.process(batch)
    assert len(stored(admin, prefix + "a")["window_features"]) == 57
    main(["--redis", url, "--config", str(CONFIG), "--drain"])
    assert len(stored(admin, prefix + "a")["window_features"]) == 60


def test_a_run_that_goes_on_after_a_drain_keeps_its_closed_windows(stack):
    client, url, admin, prefix = stack
    for step, times in enumerate([(1, 40), (50, 130)]):
        publish(client, [(MODBUS_STREAM, b"%d-%d" % (step + 1, i), entry(to_json(command(s)).encode(), prefix.encode()))
                         for i, s in enumerate(times, 1)])
        main(["--redis", url, "--config", str(CONFIG), "--drain"])
    rows = stored(admin, prefix)
    assert {row[0] for row in rows["modbus_raw"] if row[-1]} == {at(50)}  # late
    assert [(row[0], row[4]["reads"]) for row in rows["window_features"] if row[2] == "PLC-2"] == [
        (at(0), 1), (at(30), 1), (at(60), 0), (at(90), 0), (at(120), 1)]


def test_events_with_a_wrong_clock_create_no_rows_and_no_chunks(stack):
    client, url, admin, prefix = stack
    chunks = "SELECT hypertable_name, range_start FROM timescaledb_information.chunks WHERE range_end < '2026-11-01'"
    before = admin.execute(chunks).fetchall()
    good = [command(0), command(240), command(480), command(0)]  # the last one is a copy, 8 minutes behind
    wrong = [command(-7 * 86400 * i) for i in range(1, 60)] + [command(480 + 59 * 60)]
    publish(client, [(MODBUS_STREAM, b"%d-0" % i, entry(to_json(event).encode(), prefix.encode()))
                     for i, event in enumerate([*good, *wrong, command(490)], 1)])
    main(["--redis", url, "--config", str(CONFIG), "--drain"])
    rows = stored(admin, prefix)
    assert sorted((row[0], row[-1]) for row in rows["modbus_raw"]) == [(at(s), False) for s in (0, 240, 480, 490)]
    assert len(rows["quarantine"]) == 60 and admin.execute(chunks).fetchall() == before


def test_poison_entries_end_in_quarantine_and_do_no_harm(stack, capsys):
    client, url, admin, prefix = stack
    run_id = prefix + "a"
    count = "SELECT count(*) FROM quarantine WHERE stream = %s AND received_at < '1971-01-01'"  # from the ids below
    poison = [(stream, fields) for stream, fields, _ in POISON]
    poison = [(stream, {**f, b"run_id": run_id.encode()} if f.get(b"run_id") == b"run" else f) for stream, f in poison]
    good = [(TELEMETRY_STREAM, entry(TELEMETRY, run_id.encode())), (MODBUS_STREAM, entry(MODBUS, run_id.encode()))]
    publish(client, [(stream, b"%d-1" % i, fields) for i, (stream, fields) in enumerate(poison + good, 1)])
    client.xadd(MODBUS_STREAM, good[1][1], id=f"{2**64 - 1}-{2**64 - 1}")  # the largest id there is
    for _ in range(2):  # the second time there is nothing left to do
        main(["--redis", url, "--config", str(CONFIG), "--drain"])
    rows = stored(admin, run_id)
    assert (len(rows["telemetry_raw"]), len(rows["modbus_raw"]), len(rows["window_features"])) == (1, 1, 3)
    for stream in STREAMS:
        expected = sum(name == stream for name, _ in poison)
        assert admin.execute(count, (stream,)).fetchone()[0] == expected
    assert "modbus.raw: 0 received" in capsys.readouterr().out


def test_ingestion_connects_as_app_role_and_only_once(stack, capsys):
    _, url, _, _ = stack
    db = Database()
    with db.conn:
        assert db.conn.execute("SELECT current_user").fetchone() == ("app_role",)
        assert db.lock()
        with pytest.raises(SystemExit) as exit_info:
            main(["--redis", url, "--config", str(CONFIG), "--drain"])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and "already running" in err and err.count("\n") == 1


def test_nothing_is_acknowledged_when_the_database_fails(stack, monkeypatch, capsys):
    client, url, admin, prefix = stack
    publish(client, awkward_entries(prefix + "a")[:300])
    execute = Database.store

    def lose_the_connection(self, *args):
        admin.execute("SELECT pg_terminate_backend(%s)", (self.conn.info.backend_pid,))
        return execute(self, *args)

    monkeypatch.setattr(Database, "store", lose_the_connection)
    with pytest.raises(SystemExit) as exit_info:
        main(["--redis", url, "--config", str(CONFIG), "--drain"])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and err.startswith("error: ") and err.count("\n") == 1
    assert stored(admin, prefix + "a")["modbus_raw"] == []
    assert sum(client.xpending(stream, GROUP)["pending"] for stream in STREAMS) == 300


@pytest.mark.parametrize("number", STOP_SIGNALS)
def test_a_signal_stops_after_the_batch_and_a_second_one_at_once(stack, monkeypatch, capsys, number):
    client, url, admin, prefix = stack
    publish(client, awkward_entries(prefix + "a"))
    store, batches = Database.store, []

    def one_signal(self, *args):
        assert not batches, "a batch was started after the signal"
        batches.append(1)
        os.kill(os.getpid(), number)
        return store(self, *args)

    monkeypatch.setattr(Database, "store", one_signal)
    main(["--redis", url, "--config", str(CONFIG)])
    out, err = capsys.readouterr()
    batch = len(stored(admin, prefix + "a")["modbus_raw"])
    assert 0 < batch < 600 and f" {batch} stored" in out and "window rows written" in out and err == ""

    def two_signals(self, *args):
        try:
            for _ in range(2):
                os.kill(os.getpid(), number)
        except KeyboardInterrupt:
            raise psycopg.OperationalError("cannot exit pipeline mode while busy")

    monkeypatch.setattr(Database, "store", two_signals)
    main(["--redis", url, "--config", str(CONFIG)])
    out, err = capsys.readouterr()
    assert "modbus.raw: 0 received" in out and "window rows written" in out and err == ""


def test_an_idle_process_ends_when_its_database_connection_is_gone(stack):
    _, url, admin, _ = stack
    process = subprocess.Popen([sys.executable, "-m", "ingestion", "--redis", url], cwd=CONFIG.parents[1],
                               stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 20
        lock = "SELECT pid FROM pg_locks WHERE locktype = 'advisory' AND objid = %s AND granted"
        while not (row := admin.execute(lock, (LOCK_ID,)).fetchone()):
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        time.sleep(0.5)  # it waits for entries now
        admin.execute("SELECT pg_terminate_backend(%s)", row)
        _, err = process.communicate(timeout=3)
        assert process.returncode == 2 and err.startswith("error: the database failed") and err.count("\n") == 1
    finally:
        process.kill()


@pytest.mark.parametrize("url, path, message", [
    ("redis://:hunter2@localhost:1/0", CONFIG, "cannot reach Redis"),
    ("redis://user:hunter2#x@localhost/0", CONFIG, "cannot reach Redis"),
    ("redis://:hunter2@localhost:1/0?nope=hunter2", CONFIG, "cannot reach Redis: TypeError"),
    ("redis://localhost:1/0", "missing.yaml", "cannot read config"),
    ("redis://localhost:1/0", CONFIG.parent / "scenarios" / "attacks.yaml", "invalid config"),
])
def test_cli_errors_are_one_line_and_exit_2(url, path, message, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--redis", url, "--config", str(path)])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and message in err and err.count("\n") == 1 and "hunter2" not in err
