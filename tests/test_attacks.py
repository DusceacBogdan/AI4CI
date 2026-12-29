"""Tests for the attack module, scenario files and the attack registry (Milestone 2, week 3)."""

from __future__ import annotations

import json
import os
import re
import uuid
from collections import Counter
from datetime import timedelta
from functools import lru_cache

import numpy as np
import pytest

from common.registers import BY_NAME
from common.schemas import (
    MODBUS_STREAM, AttackRecord, AttackType, FunctionCode, ModbusEvent,
    ModbusStatus, Stage, TelemetryEvent,
)
from simulator.__main__ import main
from simulator.attacks import SPOOFED, STAGE_OF_PLC, _unknown_host, setpoint_at
from simulator.config import load_config
from simulator.run import Simulation, make_rngs, normal_traffic, play, simulate
from simulator.traffic import Command
from tests.test_simulator import CLEAN, CONFIG, FakeRedis, config

ROOT = CONFIG.parents[1]
SCENARIO = ROOT / "configs" / "scenarios" / "attacks.yaml"
QUIET = {  # intake pump running from the start, no writes except the attacks', no imperfections
    "plant__initial_level_m": 2.0, "traffic__operator_writes_per_hour_day": 0, "maintenance": [],
    "imperfections": CLEAN,
}


def attack(type_: str, **params) -> dict:
    return {"type": type_, **params}


def finish(sim: Simulation, observe=None) -> dict[str, list]:
    """Run to the end. Returns events per stream; observe(sim) is called after every second."""
    streams = {"telemetry.raw": [], MODBUS_STREAM: []}
    while not sim.done:
        for _, stream, event in sim.step():
            streams[stream].append(event)
        if observe:
            observe(sim)
    return streams


def seconds(cfg, ts) -> float:
    return (ts - cfg.start).total_seconds()


def from_attacker(run, record) -> list[ModbusEvent]:
    """Events from an attacking host that is not a normal source."""
    return [e for _, e in run.modbus if e.src_ip == record.src_ip]


@lru_cache
def quiet_run(*attacks: str):
    return simulate(config(duration="30m", attacks=[json.loads(a) for a in attacks], **QUIET))


# Planning: seeds, placement, scenario files

def test_same_seed_gives_the_same_attacks_and_another_seed_new_timings():
    def plan(seed):
        return Simulation(load_config(CONFIG, SCENARIO, seed=seed), run_id="r").attacks

    assert plan(1) == plan(1)
    starts = [{a.attack_type: a.start_ts for a in plan(seed)} for seed in (1, 2)]
    assert len(starts[0]) == len(starts[1]) == 4  # one attack of each type
    assert all(starts[0][t] != starts[1][t] for t in AttackType)


def test_drawn_attacks_use_unknown_hosts_hit_every_plc_and_keep_their_distance():
    cfg, rng = config(), np.random.default_rng(41)
    assert not {_unknown_host(cfg, rng) for _ in range(3000)} & {str(a.ip) for a in cfg.assets}
    plans = [Simulation(config(seed=seed, duration="1h", attacks=[attack("reconnaissance"), attack("command_flood")])
                        ).attacks for seed in range(41, 61)]
    assert {second.target_plc for _, second in plans} == {"PLC-1", "PLC-2", "PLC-3"}
    assert all(second.start_ts - first.end_ts >= timedelta(minutes=10) for first, second in plans)


@pytest.mark.parametrize("seed", [1, 19, 21])
def test_drawn_attacks_keep_their_distance_and_have_an_undisturbed_effect(seed):
    drawn = [attack("sensor_spoofing", target="PLC-3"), attack("malicious_setpoint"), attack("sensor_spoofing")]
    cfg = config(seed=seed, duration="12h", imperfections=CLEAN, attacks=drawn)
    sim, intake_on = Simulation(cfg), []
    assert [a.attack_id for a in sim.attacks] == [f"{sim.run_id}-attack-{n}" for n in (1, 2, 3)]
    for a, b in zip(sim.attacks, sim.attacks[1:]):
        assert (b.start_ts - a.end_ts).total_seconds() >= 600
    finish(sim, lambda s: intake_on.append(s.plant.intake_on))

    writes = [c for c in normal_traffic(cfg, make_rngs(seed)) if c.function_code.is_write]
    assert len(writes) > 20
    for a in sim.attacks:
        start, end, p = seconds(cfg, a.start_ts), seconds(cfg, a.end_ts), a.parameters
        flows_until = end
        if a.attack_type == AttackType.SENSOR_SPOOFING:
            lo, hi = BY_NAME[p["setpoint"]].operator_range
            assert lo <= p["value"] <= hi and abs(p["value"] - p["previous_value"]) >= (hi - lo) / 2
            assert 15 * 60 <= end - start <= 20 * 60
            start -= 300  # the history that is replayed counts too
            if a.target_plc == "PLC-2":
                start -= 300  # chlorine settles before it
        else:
            assert 75 <= p["value"] <= 200 and not p["overwritten"]
            assert 15 * 60 <= end - start <= 25 * 60
            flows_until += 300  # chlorine settles after a malicious setpoint
        assert 0 <= start and end < cfg.duration
        registers = {40022} if a.target_plc == "PLC-3" else {40012, 40002}
        if a.attack_type == AttackType.MALICIOUS_SETPOINT:
            registers = {40012}
        assert not [c for c in writes if c.register in registers and start <= c.t <= end]
        if a.target_plc == "PLC-2":
            assert all(intake_on[int(start):int(flows_until) + 1])


def test_given_starts_get_a_seeded_part_of_a_second():
    def fraction(seed):
        cfg = config(seed=seed, duration="1h", attacks=[attack("reconnaissance", start="10m")])
        return seconds(cfg, Simulation(cfg).attacks[0].start_ts) - 600

    assert 0 < fraction(1) < 1 and fraction(1) == fraction(1) != fraction(2)


@pytest.mark.parametrize("attacks, message", [
    ([attack("reconnaissance", start="10m", duration="5m"), attack("command_flood", start="14m")], "overlaps"),
    ([attack("malicious_setpoint", start="50m")], "do not fit"),  # 15 to 25 minutes by default
    ([attack("command_flood", start="59m", duration="1m")], "do not fit"),  # ends exactly with the run
    ([attack("sensor_spoofing", start="4m")], "after 300 s of history"),
    ([attack("malicious_setpoint"), attack("malicious_setpoint")], "no room"),
    ([attack("malicious_setpoint", duration="5m", value=250)], "outside the range"),
    ([attack("malicious_setpoint", duration="5m", target="PLC-1")], "target must be PLC-2"),
    ([attack("sensor_spoofing", target="PLC-1")], "target must be PLC-2 or PLC-3"),
    ([attack("sensor_spoofing", start="20m", duration="5m")], "longer than 300 s"),
    ([attack("reconnaissance", value=5)], "takes no value"),
    ([attack("sensor_spoofing", rate_multiplier=5)], "takes no rate_multiplier"),
    ([attack("command_flood", rate_multiplier=float("inf"))], "rate_multiplier"),
    ([attack("command_flood", rate_multiplier=1001)], "rate_multiplier"),
    ([attack("reconnaissance", target="PLC-9")], "target"),
])
def test_attacks_that_cannot_run_are_config_errors(attacks, message):
    with pytest.raises(ValueError, match=message):
        Simulation(config(duration="1h", attacks=attacks))


def test_scenario_merges_over_the_config_and_overrides_win(tmp_path):
    scenario = tmp_path / "s.yaml"
    scenario.write_text("plant: {seasonal_multiplier: 1.2}\nduration: 2h\nassets:\n"
                        "- {ip: 10.0.1.11, role: hmi, name: H}\n- {ip: 10.0.1.21, role: operator_station, name: O}\n"
                        "- {ip: 10.0.1.31, role: engineering_workstation, name: E}\n")
    cfg, base = load_config(CONFIG, scenario, duration="3h"), config()
    assert cfg.plant == base.plant.model_copy(update={"seasonal_multiplier": 1.2})  # dicts merge
    assert [str(a.ip) for a in cfg.assets] == ["10.0.1.11", "10.0.1.21", "10.0.1.31"]  # lists are replaced
    assert cfg.duration == 3 * 3600
    assert cfg.traffic == base.traffic


def test_default_run_id_depends_on_every_setting_and_is_the_same_everywhere(tmp_path, capsys):
    configs = [config(duration="1m"), config(duration="1m"), config(duration="2m"),
               load_config(CONFIG, SCENARIO, seed=1)]
    ids = [cfg.default_run_id() for cfg in configs]
    assert ids[0] == ids[1] and len(set(ids)) == 3
    assert all(re.fullmatch("seed-1-[0-9a-f]{6}", i) for i in ids)
    assert simulate(configs[0]).run_id == ids[0]
    main(["--config", str(CONFIG), "--duration", "1m", "--out", str(tmp_path)])
    assert f"run {ids[0]}: " in capsys.readouterr().out


@pytest.mark.parametrize("text, message", [
    ("attacks: [{type: malicious_setpoint, start: 1h}]\nduration: 1h", "do not fit"),
    ("attacks: [{type: ddos}]", "invalid config"),
    ("- a list", "not a YAML mapping"),
])
def test_cli_scenario_errors_are_one_line_and_exit_2(text, message, tmp_path, capsys):
    (tmp_path / "s.yaml").write_text(text)
    with pytest.raises(SystemExit) as exit_info:
        main(["--config", str(CONFIG), "--scenario", str(tmp_path / "s.yaml"), "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and message in err and err.count("\n") == 1
    assert not (tmp_path / "out").exists()


# The two streams

FOUR = [attack("reconnaissance", start="10m"), attack("command_flood", start="15m"),
        attack("sensor_spoofing", start="20m", duration="10m"), attack("malicious_setpoint", start="35m", duration="10m")]


def test_attacks_do_not_change_normal_modbus_events_or_their_arrival():
    base = simulate(config(duration="1h"))
    attacked = simulate(config(duration="1h", attacks=FOUR))
    # All normal ids, including the events that base loses: they must stay lost.
    normal = {e.txn_id for _, e in simulate(config(duration="1h", imperfections=CLEAN)).modbus}
    assert len(attacked.modbus) > len(base.modbus) + 4000
    assert [(a, e) for a, e in attacked.modbus if e.txn_id in normal] == base.modbus
    assert [a for a, _ in attacked.telemetry] == [a for a, _ in base.telemetry]


def test_streams_carry_no_labels_and_labels_match_the_events(tmp_path):
    cfg = config(duration="1h", imperfections=CLEAN, attacks=FOUR)
    client = FakeRedis()
    play(Simulation(cfg), tmp_path, client)
    records = [AttackRecord.model_validate_json(line) for line in (tmp_path / "attacks.jsonl").open()]
    assert [r.attack_type.value for r in records] == [a["type"] for a in FOUR]

    keys = {"telemetry.raw": set(TelemetryEvent.model_fields),
            MODBUS_STREAM: set(ModbusEvent.model_fields) - {"register_address"} | {"register"}}
    files = {"telemetry.raw": tmp_path / "telemetry.jsonl", MODBUS_STREAM: tmp_path / "modbus.jsonl"}
    for stream, path in files.items():
        lines = path.read_text().splitlines()
        assert lines == [f["event"] for s, f in client.entries if s == stream]
        assert all(set(json.loads(line)) == keys[stream] for line in lines)
        assert not re.search("attack|spoof|malicious|flood|recon", path.read_text())
    assert all(set(f) == {"run_id", "event"} for _, f in client.entries)

    events = [ModbusEvent.model_validate_json(line) for line in files[MODBUS_STREAM].open()]
    assert all(re.fullmatch("[0-9a-f]{16}", e.txn_id) for e in events)
    assert max(Counter(e.txn_id for e in events).values()) == 1
    normal = {e.txn_id for _, e in simulate(config(duration="1h", imperfections=CLEAN)).modbus}
    for r in records:
        during = [e for e in events if r.start_ts <= e.ts <= r.end_ts and e.txn_id not in normal]
        assert {e.dst_plc for e in during} == {r.target_plc} and {e.src_ip for e in during} == {r.src_ip}
        if "value" in r.parameters:  # one write at the start, one to restore
            p = r.parameters
            assert [(e.ts, e.register_address, e.value) for e in during] == [
                (r.start_ts, p["register"], p["value"]),
                (r.start_ts + timedelta(seconds=p["restored_after_s"]), p["register"], p["restored_value"])]
            expected = r.end_ts - timedelta(seconds=300 if r.attack_type == AttackType.SENSOR_SPOOFING else 0)
            assert during[1].ts == expected
        else:
            assert len(during) == r.parameters["commands"]
    assert len([e for e in events if e.txn_id not in normal]) == 4 + sum(
        r.parameters.get("commands", 0) for r in records)

    play(Simulation(config(duration="1m")), tmp_path)
    assert not (tmp_path / "attacks.jsonl").exists()  # stale labels are removed


def test_attack_events_get_the_same_imperfections_as_normal_ones():
    """Otherwise a missing loss or delay would give the attack away."""
    flood = [attack("command_flood", start="10m", duration="3m")]
    clean, noisy = (simulate(config(duration="15m", attacks=flood, **kw)) for kw in ({"imperfections": CLEAN}, {}))
    sent = len(from_attacker(clean, clean.attacks[0]))
    arrived = [(a, e) for a, e in noisy.modbus if e.src_ip == noisy.attacks[0].src_ip]
    unique, imp = len({e.txn_id for _, e in arrived}), config().imperfections
    assert abs(1 - unique / sent - imp.loss) < 0.005
    assert abs((len(arrived) - unique) / sent - imp.duplicate) < 0.0025
    delays = [(a - e.ts).total_seconds() for a, e in arrived]
    assert 0 <= min(delays) and max(delays) <= imp.jitter_s and abs(np.mean(delays) - imp.jitter_s / 2) < 0.05

    # Every event of every attack type, not only of a flood.
    lost = simulate(config(duration="1h", attacks=FOUR, imperfections={"jitter_s": 2, "loss": 1, "duplicate": 0}))
    assert not lost.modbus and not lost.telemetry
    twice = simulate(config(duration="1h", attacks=FOUR, imperfections={"jitter_s": 2, "loss": 0, "duplicate": 1}))
    assert set(Counter(e.txn_id for _, e in twice.modbus).values()) == {2}


def test_labels_are_complete_from_the_start_of_the_run(tmp_path):
    class StopsAt12Minutes(FakeRedis):
        def xadd(self, stream, fields):
            if sim.t > 720:
                raise KeyboardInterrupt

    sim = Simulation(config(duration="1h", attacks=FOUR))
    with pytest.raises(KeyboardInterrupt):
        play(sim, tmp_path, StopsAt12Minutes())
    assert [AttackRecord.model_validate_json(x) for x in (tmp_path / "attacks.jsonl").open()] == sim.attacks


def test_ctrl_c_prints_one_line_and_exits_130(tmp_path, capsys, monkeypatch):
    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr("simulator.__main__.play", interrupted)
    with pytest.raises(SystemExit) as exit_info:
        main(["--config", str(CONFIG), "--duration", "1m", "--out", str(tmp_path)])
    assert exit_info.value.code == 130 and capsys.readouterr().err == "interrupted\n"


# Each attack type

def test_reconnaissance_sweeps_registers_from_an_unknown_host():
    run = quiet_run(json.dumps(attack("reconnaissance", start="12m", duration="1m", target="PLC-2")))
    record, = run.attacks
    reads = from_attacker(run, record)
    assert str(record.src_ip) not in {str(a.ip) for a in config().assets}
    assert str(record.src_ip).startswith("10.0.1.")
    assert {e.function_code for e in reads} == {FunctionCode.READ_HOLDING_REGISTERS}
    assert {e.register_address for e in reads} == set(range(40001, 40051))
    assert len(reads) == 600 and 58 < (reads[-1].ts - reads[0].ts).total_seconds() <= 60
    assert {e.register_address for e in reads if e.status == ModbusStatus.OK} == {40011, 40012}
    assert len({round((b.ts - a.ts).total_seconds(), 3) for a, b in zip(reads, reads[1:])}) > 50  # jitter
    assert run.telemetry == quiet_run().telemetry  # no physical effect


def test_command_flood_is_50x_the_normal_rate_without_physical_effect():
    run = quiet_run(json.dumps(attack("command_flood", start="12m", duration="1m")))
    record, = run.attacks
    writes = from_attacker(run, record)
    normal = [e for _, e in quiet_run().modbus]
    assert abs(len(writes) / 60 / (len(normal) / 1800) - 50) < 1
    assert {(e.function_code, e.status) for e in writes} == {(FunctionCode.WRITE_SINGLE_REGISTER, ModbusStatus.OK)}
    assert run.telemetry == quiet_run().telemetry


BUSY = {**QUIET, "traffic__operator_writes_per_hour_day": 300}  # a dosing write about every minute


def test_flood_rewrites_current_values_also_after_operator_writes_and_another_attack():
    first = attack("sensor_spoofing", start="10m", duration="10m", value=65)
    flood = attack("command_flood", start="20m", duration="3m", target="PLC-2", rate_multiplier=20)
    one, both = (simulate(config(duration="30m", attacks=a, **BUSY)) for a in ([first], [first, flood]))
    assert len({e.value for e in from_attacker(both, both.attacks[1]) if e.register_address == 40012}) > 1
    assert both.telemetry == one.telemetry


def test_spoofing_restores_the_newest_normal_value():
    sim = Simulation(config(duration="30m", attacks=[attack("sensor_spoofing", start="5m", duration="15m")], **BUSY))
    normal, differs = Simulation(config(duration="30m", **BUSY)), []
    while not sim.done:
        sim.step(), normal.step()
        differs.append(sim.plant.setpoints != normal.plant.setpoints)
    assert any(differs[300:900]) and not any(differs[:300] + differs[901:])  # restored 5 minutes before the end
    p = sim.attacks[0].parameters
    assert p["restored_value"] != p["previous_value"]


def test_malicious_setpoint_ends_when_a_normal_write_replaces_it():
    cfg = config(duration="30m", attacks=[attack("malicious_setpoint", start="5m", duration="15m")], **BUSY)
    run, normal = simulate(cfg), simulate(config(duration="30m", **BUSY))
    record, = run.attacks
    dosing = [e.ts for _, e in normal.modbus if e.is_write and e.register_address == 40012]
    assert record.end_ts == min(ts for ts in dosing if ts > record.start_ts)
    assert record.end_ts < record.start_ts + timedelta(minutes=15)
    p = record.parameters
    assert p["overwritten"] and p["restored_value"] is None and p["restored_after_s"] is None
    ids = {e.txn_id for _, e in normal.modbus}
    assert [(e.ts, e.value) for _, e in run.modbus if e.txn_id not in ids] == [(record.start_ts, p["value"])]


def test_engineering_workstation_writes_with_fc_16_and_other_hosts_with_fc_6():
    codes = {}
    for host in ("10.0.1.30", "10.0.1.20", "10.0.1.99"):
        attacks = [attack("malicious_setpoint", start="5m", duration="6m", src_ip=host),
                   attack("sensor_spoofing", start="12m", duration="6m", src_ip=host),
                   attack("command_flood", start="20m", duration="5s", src_ip=host)]
        run = quiet_run(*map(json.dumps, attacks))
        codes[host] = {int(e.function_code) for _, e in run.modbus if str(e.src_ip) == host}
    assert codes == {"10.0.1.30": {16}, "10.0.1.20": {6}, "10.0.1.99": {6}}


def test_malicious_setpoint_pushes_chlorine_out_of_the_safe_band_and_it_recovers():
    attacks = [attack("malicious_setpoint", start="10m", duration="30m", value=150)]
    cfg = config(duration="1h", attacks=attacks, **QUIET)
    true = []
    sim = Simulation(cfg)
    events = finish(sim, lambda s: true.append(s.plant.chlorine))[MODBUS_STREAM]
    lo, hi = cfg.safe_bands[Stage.DOSING]["chlorine_mg_l"]
    record, = sim.attacks
    assert record.parameters["previous_value"] == 55 and record.target_plc == "PLC-2"
    assert str(record.src_ip) == cfg.ip("operator_station")
    assert [(e.value, e.status) for e in events if e.is_write] == [(150, ModbusStatus.OK), (55, ModbusStatus.OK)]
    assert all(lo < c < hi for c in true[:600])
    assert min(true[15 * 60:40 * 60]) > hi
    assert all(lo < c < hi for c in true[45 * 60:])
    assert abs(true[-1] - true[0]) < 0.001


@pytest.mark.parametrize("plc", ["PLC-2", "PLC-3"])
def test_spoofing_hides_a_real_process_change(plc):
    attacks = [attack("sensor_spoofing", start="10m", duration="30m", target=plc)]
    cfg = config(duration="1h", attacks=attacks, **QUIET)
    spoofed, honest = Simulation(cfg), Simulation(cfg)
    honest.replays.clear()  # the same writes, but the sensors tell the truth
    record, = spoofed.attacks
    stage, fields = STAGE_OF_PLC[plc], SPOOFED[plc][1]
    a, b = finish(spoofed), finish(honest)
    assert a[MODBUS_STREAM] == b[MODBUS_STREAM]

    def window(run, start, end):  # readings of the main field from start to end, in seconds of the attack
        times = [(e, (e.ts - record.start_ts).total_seconds()) for e in run["telemetry.raw"] if e.stage == stage]
        return np.array([getattr(e, fields[0]) for e, t in times if start <= t < end])

    noise = cfg.telemetry.noise_std[fields[0]]
    before, during = window(b, -300, 0), window(a, 0, 1800)
    assert len(before) == 60 and len(during) == 360
    # The sensors show the 5 minutes before the attack, with fresh noise: same level, no exact copies.
    assert abs(during.mean() - before.mean()) < 0.5 * noise and 0.8 * noise < during.std() < 1.2 * noise
    assert (during == np.concatenate([before, during[:-60]])).mean() < 0.1
    # The process moved, from 5 minutes after the start until the restore write.
    fake, real = window(a, 300, 1500), window(b, 300, 1500)
    assert abs(real.mean() - before.mean()) > 5 * noise
    assert (fake - real).std() < 0.2 * noise  # both have the noise an honest reading has
    # It is back to normal when the true readings return: no jump at the end of the replay.
    assert abs(window(a, 1800, 2100).mean() - before.mean()) < 0.5 * noise

    # Only the replayed fields differ, only in this stage and only during the attack.
    for x, y in zip(a["telemetry.raw"], b["telemetry.raw"], strict=True):
        if x != y:
            assert x.stage == stage and record.start_ts <= x.ts < record.end_ts
            assert x.model_dump(exclude=set(fields)) == y.model_dump(exclude=set(fields))


def test_replay_loops_the_true_values_of_the_five_minutes_before_the_attack():
    cfg = config(duration="30m", telemetry__noise_std={}, attacks=[attack("sensor_spoofing", start="10m", duration="15m")],
                 **QUIET)
    # A dose change during the history, so that its readings differ from each other.
    change = Command(400.5, "x", "10.0.1.20", "PLC-2", FunctionCode.WRITE_SINGLE_REGISTER, 40012, 90)
    sim = Simulation(cfg, [change])
    start = sim.attacks[0].start_ts
    readings = [((e.ts - start).total_seconds(), e.chlorine_mg_l) for e in finish(sim)["telemetry.raw"]
                if e.stage == Stage.DOSING]
    before = [v for t, v in readings if -300 <= t < 0]
    assert len(before) == 60 and len(set(before)) > 20
    assert [v for t, v in readings if 0 <= t < 900] == before * 3


def test_setpoint_at_returns_the_last_accepted_write():
    def write(t, value, **kw):
        return Command(t, "x", "10.0.1.20", "PLC-2", FunctionCode.WRITE_SINGLE_REGISTER, 40012, value, **kw)

    commands = [write(10, 60), write(20, 500), write(30, 62, busy=True), write(40, 48)]
    assert [setpoint_at(commands, "dosing_rate_sp", t) for t in (5, 15, 35, 45)] == [55, 60, 60, 48]
    assert setpoint_at(commands, "pressure_sp", 45) == 210


# Registry in TimescaleDB

def skip_or_fail(reason: str) -> None:
    """For tests that need the Docker services. In CI these must run, so a skip would hide a problem."""
    (pytest.fail if os.environ.get("CI") else pytest.skip)(reason)


@pytest.fixture
def database(monkeypatch):
    """Admin connection to the local database, with the settings of .env. Skips without one."""
    import psycopg

    if (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and not name.startswith("#") and name not in os.environ:
                monkeypatch.setenv(name, value)

    def connect(user=None, password=None):
        return psycopg.connect(
            host="localhost", port=os.environ.get("TIMESCALE_PORT", "5432"), dbname=os.environ["POSTGRES_DB"],
            user=user or os.environ["POSTGRES_USER"], password=password or os.environ["POSTGRES_PASSWORD"],
            connect_timeout=2, autocommit=True)

    try:
        connect().close()
    except (KeyError, psycopg.OperationalError):
        skip_or_fail("no database reachable")
    return connect


def test_registry_replaces_labels_on_rerun_and_app_role_cannot_read_them(database, tmp_path):
    import psycopg

    run_id = f"test-{uuid.uuid4().hex[:12]}"
    query = ("SELECT attack_id, run_id, attack_type, start_ts, end_ts, target_plc, host(src_ip) AS src_ip, parameters"
             " FROM ground_truth.attack_registry WHERE run_id = %s ORDER BY start_ts")
    common = ["--config", str(CONFIG), "--run-id", run_id, "--registry", "--out", str(tmp_path)]
    scenario = tmp_path / "s.yaml"
    scenario.write_text(json.dumps({"duration": "1h", "attacks": FOUR}))  # JSON is valid YAML
    with database() as admin:
        admin.row_factory = psycopg.rows.dict_row
        try:
            for seed in ("1", "2"):  # the second run replaces the rows of the first
                main(common + ["--scenario", str(scenario), "--seed", seed])
                rows = [AttackRecord(**row) for row in admin.execute(query, (run_id,))]
                written = [AttackRecord.model_validate_json(x) for x in (tmp_path / "attacks.jsonl").open()]
                assert len(rows) == 4 and rows == written
            main(common + ["--duration", "1m"])  # no attacks: the old labels must go
            assert admin.execute(query, (run_id,)).fetchall() == []
        finally:
            admin.execute("DELETE FROM ground_truth.attack_registry WHERE run_id = %s", (run_id,))
    with database("app_role", os.environ["APP_DB_PASSWORD"]) as app:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            app.execute("SELECT count(*) FROM ground_truth.attack_registry")


def test_cli_replaces_the_labels_in_one_transaction_before_the_run(tmp_path, monkeypatch):
    log = []

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            log.append("commit")

        def execute(self, sql, params):
            log.append((sql.split()[0], params))

    for key in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        monkeypatch.setenv(key, "dummy")
    def connect(**kwargs):
        assert not kwargs.get("autocommit")  # it would leave half of the labels after a failure
        return FakeConnection()

    monkeypatch.setattr("psycopg.connect", connect)
    monkeypatch.setattr("simulator.__main__.play", lambda *args: log.append("run") or Counter())
    scenario = tmp_path / "s.yaml"
    scenario.write_text(json.dumps({"duration": "1h", "attacks": FOUR}))
    main(["--config", str(CONFIG), "--scenario", str(scenario), "--out", str(tmp_path), "--registry"])
    planned = Simulation(load_config(CONFIG, scenario)).attacks
    assert [x if isinstance(x, str) else x[0] for x in log] == ["DELETE"] + ["INSERT"] * 4 + ["commit", "run"]
    assert log[0][1] == (planned[0].run_id,)
    assert [params[:7] for _, params in log[1:5]] == [
        (r.attack_id, r.run_id, r.attack_type.value, r.start_ts, r.end_ts, r.target_plc, r.src_ip) for r in planned]
    assert [params[7].obj for _, params in log[1:5]] == [r.parameters for r in planned]


@pytest.mark.parametrize("name, value, message", [
    ("POSTGRES_PASSWORD", None, "POSTGRES_PASSWORD"),
    ("TIMESCALE_PORT", "1", "cannot write to the attack registry"),
])
def test_registry_errors_are_one_line_and_exit_2(name, value, message, monkeypatch, tmp_path, capsys):
    for key in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        monkeypatch.setenv(key, "dummy")
    monkeypatch.setenv(name, value) if value else monkeypatch.delenv(name)
    with pytest.raises(SystemExit) as exit_info:
        main(["--config", str(CONFIG), "--duration", "1m", "--out", str(tmp_path), "--registry"])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and message in err and err.count("\n") == 1
