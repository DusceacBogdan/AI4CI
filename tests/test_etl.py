"""Tests for the offline ETL and the replay tool. The ones that use `stack` need the Docker services."""

from __future__ import annotations

import json
import random
import time
from datetime import datetime
from pathlib import Path

import pytest
import redis

import etl.snapshots
from common.reference import load_reference
from common.schemas import MODBUS_STREAM, TELEMETRY_STREAM, AttackRecord
from etl.__main__ import main
from etl.replay import read_files, replay
from etl.snapshots import FEATURES, SCHEMA, Snapshot, attack_free, load_snapshot, make_table, write_snapshot
from etl.splits import Split, build_split, load_splits
from etl.stored_runs import compare
from features.windows import FEATURE_VERSION, Row, build_rows
from ingestion.__main__ import main as ingest
from ingestion.pipeline import STREAMS
from simulator.config import load_config
from simulator.registry import store_labels
from simulator.run import Simulation, play, simulate, to_json
from tests.test_attacks import FOUR, ROOT, attack, database  # noqa: F401  (database is a fixture)
from tests.test_features import at, command, dosing
from tests.test_ingestion import signal_handlers, stack, stored  # noqa: F401  (fixtures)
from tests.test_simulator import CONFIG, config

REFERENCE = load_reference(CONFIG)


def record(start: float, end: float, kind="command_flood", plc="PLC-2", run_id="run", number=1) -> AttackRecord:
    return AttackRecord(attack_id=f"{run_id}-attack-{number}", run_id=run_id, attack_type=kind, start_ts=at(start),
                        end_ts=at(end), target_plc=plc)


def empty_rows(windows: int) -> list[Row]:
    return [Row(at(30 * i), plc, {}) for i in range(windows) for plc in ("PLC-1", "PLC-2", "PLC-3")]


def labelled(attacks, windows=6, plc="PLC-2") -> list[int]:
    """Start (s) of the windows of a PLC that carry a label."""
    table = make_table("run", empty_rows(windows), attacks).to_pylist()
    assert all((r["label"] == "normal") == (r["attack_id"] is None) for r in table)
    return [(r["window_start"] - at(0)).seconds for r in table if r["plc_id"] == plc and r["label"] != "normal"]


# Labels and attack-free rows

@pytest.mark.parametrize("start, end, expected", [
    (30, 60, [30, 60]),  # both ends belong to the attack, the end of a window does not belong to the window
    (29.999, 59.999, [0, 30]),
    (61, 62, [60]),
    (-10, 0, [0]),
    (10, 100, [0, 30, 60, 90]),
])
def test_a_window_gets_the_label_of_an_attack_that_overlaps_it(start, end, expected):
    assert labelled([record(start, end)]) == expected
    assert labelled([record(start, end)], plc="PLC-1") == []


def test_if_two_attacks_share_a_window_the_earlier_one_gets_it():
    table = make_table("run", empty_rows(3), [record(5, 35), record(40, 65, "reconnaissance", number=2)]).to_pylist()
    assert [r["attack_id"] for r in table if r["plc_id"] == "PLC-2"] == [
        "run-attack-1", "run-attack-1", "run-attack-2"]


def test_attack_free_rows_leave_out_the_attack_and_5_minutes_after_it():
    attacks = [record(40, 60)]
    tables = [make_table(run_id, empty_rows(15), attacks if run_id == "run" else []) for run_id in ("other", "run")]
    for table, attacked in zip(tables, (False, True)):
        free = attack_free(Snapshot(table, attacks, {}))
        starts = {plc: [(r["window_start"] - at(0)).seconds for r, f in zip(table.to_pylist(), free)
                        if f and r["plc_id"] == plc] for plc in ("PLC-1", "PLC-2")}
        assert starts["PLC-1"] == list(range(0, 450, 30))
        assert starts["PLC-2"] == ([0, 390, 420] if attacked else list(range(0, 450, 30)))  # 360 is 5 minutes after


def test_rows_have_fixed_columns_and_are_sorted():
    rows = build_rows(REFERENCE, [command(1, value=60), dosing(5, chlorine=0.4), command(40), command(65)])
    random.Random(1).shuffle(rows)
    table = make_table("run", rows, [])
    assert table.schema == SCHEMA and table.column_names == [
        "run_id", "window_start", "plc_id", *FEATURES, "label", "attack_id"]
    assert set(FEATURES) == {name for row in rows for name in row.features}
    records = table.to_pylist()
    assert [(r["plc_id"], r["window_start"]) for r in records] == [
        (plc, at(s)) for plc in ("PLC-1", "PLC-2", "PLC-3") for s in (0, 30, 60)]
    assert records[3]["chlorine_mg_l_last"] == 0.4 and records[3]["sp_dosing_rate_sp"] == 60
    assert records[0]["chlorine_mg_l_last"] is None and records[0]["sp_dosing_rate_sp"] is None  # another PLC


# Snapshots

def test_splits_are_those_of_the_plan(monkeypatch):
    monkeypatch.chdir(ROOT)
    splits = load_splits()
    assert {name: (s.first_seed, s.last_seed) for name, s in splits.items()} == {
        "train": (1, 20), "validation": (21, 25), "validation_known_source": (21, 25), "test": (26, 35),
        "sweep": (101, 108), "sweep_validation": (109, 110), "trial": (81, 99)}
    assert [name for name, s in splits.items() if s.sweep] == ["sweep", "sweep_validation"]
    attacks = {name: [(a.type.value, a.target, a.src_ip and str(a.src_ip))
                      for a in load_config("configs/plant.yaml", s.scenario).attacks] for name, s in splits.items()}
    four = ["reconnaissance", "malicious_setpoint", "sensor_spoofing", "command_flood"]
    assert attacks["train"] == attacks["validation"] == [(kind, None, None) for kind in four]
    hmi = "10.0.1.10"
    assert attacks["validation_known_source"] == list(zip(four, [None] * 4, [hmi, None, None, hmi]))
    assert attacks["test"] == attacks["trial"] == attacks["train"] + [("sensor_spoofing", "PLC-3", None)]
    sweep = load_config("configs/plant.yaml", splits["sweep"].scenario)
    assert splits["sweep_validation"].scenario == splits["sweep"].scenario and sweep.duration == 86400
    assert attacks["sweep"] == [] and sweep.imperfections.loss == 0


def test_a_split_is_built_twice_with_the_same_result(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    scenario = tmp_path / "s.yaml"
    scenario.write_text(json.dumps({"duration": "50m", "attacks": FOUR}))  # JSON is valid YAML
    split = Split(first_seed=99, last_seed=100, scenario=str(scenario))  # sorted as text, run 100 comes first
    built = [build_split("small", split, tmp_path / out) for out in ("a", "b")]
    build_split("small", split, tmp_path / "a")  # replaces the first one
    for name in ("windows.parquet", "attacks.jsonl"):
        assert (tmp_path / "a/small" / name).read_bytes() == (tmp_path / "b/small" / name).read_bytes()
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["small"]  # nothing temporary is left

    table, attacks, manifest = load_snapshot(tmp_path / "a/small")
    assert table == built[0].table and attacks == built[0].attacks and manifest == built[0].manifest
    assert manifest["split"] == "small" and manifest["seeds"] == [99, 100] and manifest["rows"] == 2 * 100 * 3
    assert manifest["feature_version"] == FEATURE_VERSION and sum(manifest["rows_per_label"].values()) == 600
    # The manifest alone is enough to build the rows of a run again.
    raw = {**manifest["config"], "seed": 100}
    run = simulate(config(**raw))
    assert run.run_id == manifest["run_ids"][1]
    rows = make_table(run.run_id, build_rows(REFERENCE, [e for _, e in run.telemetry + run.modbus]), run.attacks)
    assert table.slice(0, 300) == rows and attacks[:4] == run.attacks


def test_the_manifest_says_if_the_code_was_not_committed(monkeypatch):
    for status, dirty in ((" M x\n", True), ("", False)):
        reply = type("Reply", (), {"stdout": status})
        monkeypatch.setattr(etl.snapshots.subprocess, "run", lambda *args, **kwargs: reply)
        assert etl.snapshots.git_state()["git_dirty"] is dirty


def small_snapshot(folder, split="small"):
    return write_snapshot(folder, make_table("run", empty_rows(2), [record(1, 5)]), [record(1, 5)], {"split": split})


def test_an_interrupted_build_keeps_the_old_snapshot(tmp_path, monkeypatch):
    small_snapshot(tmp_path / "x")

    def interrupt(record):
        raise KeyboardInterrupt

    monkeypatch.setattr(etl.snapshots, "to_json", interrupt)
    for name in ("x", "y"):
        with pytest.raises(KeyboardInterrupt):
            small_snapshot(tmp_path / name)
    assert [p.name for p in tmp_path.iterdir()] == ["x"] and load_snapshot(tmp_path / "x").table.num_rows == 6


def test_if_the_new_snapshot_cannot_take_its_place_the_old_one_comes_back(tmp_path, monkeypatch):
    small_snapshot(tmp_path / "x")
    rename = Path.rename

    def fail_for_the_new_one(self, target):
        if self.name == "new":
            raise KeyboardInterrupt
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_for_the_new_one)
    with pytest.raises(KeyboardInterrupt):
        small_snapshot(tmp_path / "x")
    assert [p.name for p in tmp_path.iterdir()] == ["x"] and load_snapshot(tmp_path / "x").table.num_rows == 6


def stored_snapshot(folder, run_id):
    return write_snapshot(folder, make_table(run_id, empty_rows(1), []), [], {"run_ids": [run_id]})


@pytest.mark.parametrize("name, content, message", [
    ("my-notes.txt", "keep", "it also holds my-notes.txt"),
    ("manifest.json", "[]", "is not the manifest of a snapshot"),
    ("manifest.json", '{"name": "a web app"}', "is not the manifest of a snapshot"),
    ("manifest.json", None, "is missing or is not"),
])
def test_a_build_never_replaces_a_folder_that_is_not_just_a_snapshot(tmp_path, name, content, message):
    stored_snapshot(tmp_path / "x", "run")
    (tmp_path / "x" / name).write_text(content) if content else (tmp_path / "x" / name).unlink()
    before = {p.name: p.read_bytes() for p in (tmp_path / "x").iterdir()}
    with pytest.raises(ValueError, match=message):
        stored_snapshot(tmp_path / "x", "run")
    assert {p.name: p.read_bytes() for p in (tmp_path / "x").iterdir()} == before


def test_a_build_never_replaces_the_snapshot_of_something_else(tmp_path):
    small_snapshot(tmp_path / "train", split="train")
    with pytest.raises(ValueError, match="holds the snapshot of train"):  # a stored run with the id "train"
        stored_snapshot(tmp_path / "train", "train")
    stored_snapshot(tmp_path / "x", "run")
    stored_snapshot(tmp_path / "x", "run")
    with pytest.raises(ValueError, match="holds the snapshot of .'run'"):  # the same folder on macOS
        stored_snapshot(tmp_path / "x", "RUN")
    with pytest.raises(ValueError, match="holds the snapshot of .'run'"):
        small_snapshot(tmp_path / "x")


@pytest.mark.parametrize("name, content", [
    ("manifest.json", b"{}"), ("manifest.json", b"[]"), ("manifest.json", b"\xff\xfe\x00"), ("manifest.json", None),
    ("windows.parquet", b"PAR1"), ("windows.parquet", None),
    ("attacks.jsonl", b""), ("attacks.jsonl", b'{"attack_id": "ru'), ("attacks.jsonl", None),
])
def test_a_missing_or_cut_file_of_a_snapshot_is_named(tmp_path, name, content):
    small_snapshot(tmp_path / "x")
    path = tmp_path / "x" / name
    path.unlink() if content is None else path.write_bytes(content)
    with pytest.raises(ValueError, match=name):
        load_snapshot(tmp_path / "x")


def test_another_feature_version_is_refused(tmp_path):
    small_snapshot(tmp_path / "x")
    path = tmp_path / "x/manifest.json"
    path.write_text(path.read_text().replace(f'"feature_version": {FEATURE_VERSION}', '"feature_version": 0'))
    with pytest.raises(ValueError, match=f"feature version 0, this code needs {FEATURE_VERSION}"):
        load_snapshot(tmp_path / "x")


def test_compare_counts_rows_and_values():
    online = [Row(at(0), "PLC-1", {"a": 1, "b": None}), Row(at(30), "PLC-1", {"a": 1, "b": 2}),
              Row(at(60), "PLC-1", {"a": 1, "b": 2}), Row(at(90), "PLC-1", {"a": 1, "b": 2})]
    offline = [Row(at(0), "PLC-1", {"a": 1, "b": 0}), Row(at(30), "PLC-1", {"a": 1.0, "b": 2}),
               Row(at(60), "PLC-1", {"a": 3, "b": 4}), Row(at(60), "PLC-2", {"a": 1})]
    assert compare(online, offline) == {
        "rows_compared": 3, "rows_that_differ": 2, "values_compared": 6, "values_that_differ": 3,
        "rows_that_differ_per_feature": {"a": 1, "b": 2}, "rows_only_online": 1, "rows_only_offline": 1}


def test_a_missing_feature_is_not_the_same_as_none():
    result = compare([Row(at(0), "PLC-1", {"a": None})], [Row(at(0), "PLC-1", {})])
    assert result["rows_that_differ_per_feature"] == {"a": 1} and result["values_compared"] == 1


# Replay

class FakeRedis:
    """Records what reaches Redis, and when."""

    def __init__(self):
        self.queue, self.entries = [], []

    def pipeline(self, transaction):
        return self

    def __len__(self):
        return len(self.queue)

    def xadd(self, stream, fields):
        self.queue.append((stream, fields))

    def execute(self):
        self.entries += [(time.monotonic(), *entry) for entry in self.queue]
        self.queue = []


def test_replay_sends_every_event_once_in_time_order(tmp_path):
    sim = Simulation(config(seed=41, duration="5m", imperfections={"jitter_s": 20, "loss": 0.02, "duplicate": 0.05}))
    counts = play(sim, tmp_path)
    events = read_files(tmp_path)
    assert len(events) == counts.total()
    client = FakeRedis()
    sent = replay(events, client, "new", speed=0)
    assert sent[TELEMETRY_STREAM] < counts[TELEMETRY_STREAM] and sum(sent.values()) == len(client.entries)
    assert {fields["run_id"] for *_, fields in client.entries} == {"new"}
    times = [datetime.fromisoformat(json.loads(fields["event"])["ts"].replace("Z", "+00:00"))
             for *_, fields in client.entries]
    assert times == sorted(times)
    for stream, name in ((TELEMETRY_STREAM, "telemetry.jsonl"), (MODBUS_STREAM, "modbus.jsonl")):
        lines = [fields["event"] for _, s, fields in client.entries if s == stream]
        assert len(lines) == len(set(lines)) == sent[stream]
        assert set(lines) == set((tmp_path / name).read_text().splitlines())


def test_a_successful_replay_does_not_print_the_redis_url(tmp_path, monkeypatch, capsys):
    class Client(FakeRedis):
        def ping(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    play(Simulation(config(duration="1m")), tmp_path)
    monkeypatch.setattr(redis.Redis, "from_url", lambda url: Client())
    url = "redis://:hunter2@localhost:6379/0"
    main(["replay", "--dir", str(tmp_path), "--redis", url, "--as", "new", "--speed", "0"])
    output = "".join(capsys.readouterr())
    assert "events published" in output and "hunter2" not in output


def test_replay_keeps_the_pace():
    client, begin = FakeRedis(), time.monotonic()
    replay([command(4), command(0), dosing(0), command(2)], client, "new", speed=10)
    assert [stream for _, stream, _ in client.entries] == [MODBUS_STREAM, TELEMETRY_STREAM, *[MODBUS_STREAM] * 2]
    waits = [t - begin for t, *_ in client.entries]
    assert waits[1] < 0.2 <= waits[2] < 0.4 <= waits[3] < 2


@pytest.mark.parametrize("line", [b"{", b"\x89PNG\xff\x00"])
def test_a_broken_line_is_named(tmp_path, line):
    (tmp_path / "telemetry.jsonl").write_bytes(to_json(dosing(0)).encode() + b"\n" + line + b"\n")
    with pytest.raises(ValueError, match="telemetry.jsonl, line 2 is not a valid TelemetryEvent"):
        read_files(tmp_path)


# With Redis and TimescaleDB

def test_a_stored_run_and_its_replay_give_the_offline_rows(stack, tmp_path, capsys, monkeypatch):  # noqa: F811
    client, url, admin, prefix = stack
    monkeypatch.chdir(ROOT)
    old, new = prefix + "a", prefix + "b"
    noisy = {"jitter_s": 20, "loss": 0.02, "duplicate": 0.03}
    attacks = [attack("reconnaissance", start="2m"), attack("command_flood", start="6m", duration=20, target="PLC-1")]
    cfg = config(seed=41, duration="10m", imperfections=noisy, attacks=attacks)
    run = simulate(cfg, run_id=old)
    expected = make_table(old, build_rows(REFERENCE, [e for _, e in run.telemetry + run.modbus]), run.attacks)
    late_label = record(3600, 3700, run_id=old, number=3)  # as after an interrupted run
    early_label = record(-3700, -3600, run_id=old, number=4)
    try:
        store_labels(old, [*run.attacks, late_label, early_label])
        play(Simulation(cfg, run_id=old), client=client)
        ingest(["--redis", url, "--drain"])
        before = stored(admin, old)
        capsys.readouterr()

        main(["run", old, "--out", str(tmp_path)])
        table, labels, manifest = load_snapshot(tmp_path / old)
        assert table == expected and labels == run.attacks
        assert manifest["attacks_outside_the_events"] == 2 and "2 attacks lie outside" in capsys.readouterr().out
        online = {(row[0], row[2]): row[4] for row in before["window_features"]}
        offline = {(row.start, row.plc_id): row.features
                   for row in build_rows(REFERENCE, [e for _, e in run.telemetry + run.modbus])}
        c = manifest["online_vs_offline"]
        assert c["rows_that_differ"] == sum(online[key] != offline[key] for key in online) > 10  # late events
        assert c["rows_compared"] == 60 and c["rows_only_online"] == c["rows_only_offline"] == 0

        client.delete(*STREAMS)
        main(["replay", "--run-id", old, "--redis", url, "--as", new, "--speed", "0"])
        ingest(["--redis", url, "--drain"])
        main(["run", new, "--out", str(tmp_path)])
        out = capsys.readouterr().out
        assert "0 of 1500 values differ, in 0 of 60 rows" in out and "every row is labelled normal" in out
        after = stored(admin, new)
        assert {(row[0], row[2]): row[4] for row in after["window_features"]} == offline
        for name in ("telemetry_raw", "modbus_raw"):  # the same events, but none is late now
            assert [row[:-1] for row in after[name]] == [row[:-1] for row in before[name]]
            assert any(row[-1] for row in before[name]) and not any(row[-1] for row in after[name])
        assert stored(admin, old) == before

        admin.execute("UPDATE window_features SET feature_version = 0 WHERE run_id = %s AND plc_id = 'PLC-2'", (old,))
        with pytest.raises(SystemExit) as exit_info:
            main(["run", old, "--out", str(tmp_path)])
        err = capsys.readouterr().err
        assert exit_info.value.code == 2 and "online features" in err and "version 0" in err and err.count("\n") == 1
    finally:
        admin.execute("DELETE FROM ground_truth.attack_registry WHERE run_id = %s", (old,))


def test_an_unknown_run_id_is_a_one_line_error(stack, capsys):  # noqa: F811
    with pytest.raises(SystemExit) as exit_info:
        main(["run", stack[3]])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and "no events of run" in err and err.count("\n") == 1


@pytest.mark.parametrize("args, message", [
    (["split", "nope"], "no split nope"),
    (["run", "../x"], "cannot be the name of a folder"),
    (["run", "x"], "ETL_DB_PASSWORD"),
    (["replay", "--run-id", "a", "--as", "a"], "Ingestion would drop them"),
    (["replay", "--run-id", "a", "--as", ""], "1 to 128 printable characters"),
    (["replay", "--run-id", "a", "--as", "b/c"], "cannot be the name of a folder"),
    (["replay", "--run-id", "a", "--as", "\U0001f600" * 64], "cannot be the name of a folder"),  # 256 bytes
    (["replay", "--dir", ".", "--as", "b"], "cannot reach Redis: ConnectionError"),
    (["replay", "--dir", ".", "--as", "b", "--redis", "redis://u:hunter2#x@localhost/0"], "cannot reach Redis"),
    (["replay", "--dir", ".", "--as", "b", "--redis", "redis://:hunter2@localhost:1/0?nope=hunter2"], "TypeError"),
])
def test_cli_errors_are_one_line_and_exit_2(args, message, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("POSTGRES_DB", "plant")
    monkeypatch.delenv("ETL_DB_PASSWORD", raising=False)
    if args[0] == "replay" and "--redis" not in args:
        args = [*args, "--redis", "redis://:hunter2@localhost:1/0"]
    with pytest.raises(SystemExit) as exit_info:
        main(args)
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and message in err and err.count("\n") == 1 and "hunter2" not in err


def test_the_replayed_run_id_must_differ_from_the_labels_in_the_folder(tmp_path, capsys):
    small_snapshot(tmp_path / "x")  # its attacks.jsonl holds the run id "run"
    with pytest.raises(SystemExit):
        main(["replay", "--dir", str(tmp_path / "x"), "--redis", "redis://localhost:1/0", "--as", "run"])
    assert "run is the run id of the recorded events" in capsys.readouterr().err
