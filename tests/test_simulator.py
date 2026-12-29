"""Tests for simulator v1 (Milestone 2, week 2)."""

from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from common.reference import WEEKDAYS
from common.schemas import (
    MODBUS_STREAM, TELEMETRY_STREAM, FunctionCode, ModbusEvent, ModbusStatus, Stage, TelemetryEvent,
)
from simulator.__main__ import main
from simulator.config import Config
from simulator.plant import Plant
from simulator.run import TELEMETRY_INTERVAL_S, Simulation, play, simulate, to_json
from simulator.traffic import Command, engineering_writes, operator_writes

CONFIG = Path(__file__).parents[1] / "configs" / "plant.yaml"
CLEAN = {"jitter_s": 0, "loss": 0, "duplicate": 0}  # no imperfections


def config(**changes) -> Config:
    """Default config with changes; 'section__key' sets a nested key."""
    raw = yaml.safe_load(CONFIG.read_text())
    for key, value in changes.items():
        section, _, name = key.partition("__")
        if name:
            raw[section][name] = value
        else:
            raw[key] = value
    return Config.model_validate(raw)


@lru_cache
def day_run():
    return simulate(config(duration="1d", imperfections=CLEAN))


@lru_cache
def six_hour_run(imperfections: bool):
    cfg = config(duration="6h") if imperfections else config(duration="6h", imperfections=CLEAN)
    return simulate(cfg)


def cli(out: Path, seed: int) -> Path:
    main(["--config", str(CONFIG), "--seed", str(seed), "--duration", "30m", "--out", str(out)])
    return out


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("runs")
    return cli(base / "a", 1), cli(base / "b", 1), cli(base / "c", 2)


def test_same_seed_gives_identical_files_and_other_seed_differs(runs):
    a, b, c = runs
    for name in ("telemetry.jsonl", "modbus.jsonl"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
        assert (a / name).read_bytes() != (c / name).read_bytes()


def test_committed_samples_regenerate(tmp_path):
    """Equal up to rounding, so that another CPU or numpy version passes too.

    The exact byte check is manual, see data/samples/README.md.
    """
    samples = CONFIG.parents[1] / "data" / "samples"
    out = cli(tmp_path, 1)  # the command in data/samples/README.md
    for name in ("telemetry.jsonl", "modbus.jsonl"):
        new, old = ([json.loads(line) for line in (d / name).open()] for d in (out, samples))
        assert len(new) == len(old)
        for a, b in zip(new, old):
            assert a.keys() == b.keys()
            for key, value in b.items():
                assert a[key] == (pytest.approx(value, abs=0.002, rel=0) if isinstance(value, float) else value)
    assert not (out / "attacks.jsonl").exists()


def test_every_written_event_validates(runs):
    a = runs[0]
    telemetry = [TelemetryEvent.model_validate_json(line) for line in (a / "telemetry.jsonl").open()]
    modbus = [ModbusEvent.model_validate_json(line) for line in (a / "modbus.jsonl").open()]
    assert len(telemetry) > 1000 and len(modbus) > 2000
    assert all(e.ts.utcoffset() == timedelta(0) for e in telemetry + modbus)


def test_telemetry_cadence_and_per_stage_seq():
    run = six_hour_run(False)
    for stage in Stage:
        events = [e for _, e in run.telemetry if e.stage == stage]
        assert len(events) == 6 * 3600 // TELEMETRY_INTERVAL_S
        assert [e.seq for e in events] == list(range(len(events)))
        gaps = {(b.ts - a.ts).total_seconds() for a, b in zip(events, events[1:])}
        assert gaps == {TELEMETRY_INTERVAL_S}


def test_without_imperfections_nothing_is_lost_duplicated_or_late():
    run = six_hour_run(False)
    assert all(arrival == e.ts for arrival, e in run.telemetry + run.modbus)
    keys = [(e.stage, e.seq) for _, e in run.telemetry]
    assert len(set(keys)) == len(keys)
    txns = [e.txn_id for _, e in run.modbus]
    assert len(set(txns)) == len(txns)


def test_some_normal_hmi_reads_get_plc_busy_exceptions():
    cfg, run = config(), six_hour_run(False)
    hmi_reads = [e for _, e in run.modbus if str(e.src_ip) == cfg.ip("hmi")]
    exceptions = [e for _, e in run.modbus if e.status == ModbusStatus.EXCEPTION]
    assert exceptions and all(str(e.src_ip) == cfg.ip("hmi") and not e.is_write for e in exceptions)
    assert abs(len(exceptions) / len(hmi_reads) - cfg.traffic.hmi_exception_rate) < 0.0005


def test_hmi_polls_each_plc_about_every_2_seconds():
    cfg, run = config(), six_hour_run(False)
    tr = cfg.traffic
    for plc in ("PLC-1", "PLC-2", "PLC-3"):
        gaps = np.diff([e.ts.timestamp() for _, e in run.modbus
                        if str(e.src_ip) == cfg.ip("hmi") and e.dst_plc == plc])
        assert abs(gaps.mean() - tr.hmi_poll_s) < 0.01
        assert abs(gaps - tr.hmi_poll_s).max() <= tr.hmi_jitter_s + 0.001


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_operator_writes_more_often_by_day_than_by_night(seed):
    cfg = config(duration="10d")
    tr = cfg.traffic
    writes = operator_writes(cfg, np.random.default_rng(seed))
    hours = Counter(
        "day" if tr.day_hours[0] <= (cfg.start + timedelta(seconds=c.t)).hour < tr.day_hours[1] else "night"
        for c in writes
    )
    day_hours = 10 * (tr.day_hours[1] - tr.day_hours[0])
    day_rate, night_rate = hours["day"] / day_hours, hours["night"] / (240 - day_hours)
    assert abs(day_rate - tr.operator_writes_per_hour_day) < 0.25 * tr.operator_writes_per_hour_day
    assert abs(night_rate - tr.operator_writes_per_hour_night) < 0.5 * tr.operator_writes_per_hour_night
    assert day_rate > 3 * night_rate


def test_injected_command_does_not_change_which_normal_events_survive():
    cfg = config(duration="30m")
    injected = Command(60.0, "injected", "10.0.1.99", "PLC-1", FunctionCode.READ_HOLDING_REGISTERS, 40001)
    survivors = [
        sorted((arrival, e.txn_id) for arrival, e in run.modbus if e.txn_id != "injected")
        for run in (simulate(cfg), simulate(cfg, [injected]))
    ]
    assert survivors[0] == survivors[1]


def test_imperfection_rates_are_near_config():
    clean, noisy = six_hour_run(False), six_hour_run(True)
    imp = config().imperfections
    for key, clean_stream, noisy_stream in (
        (lambda e: (e.stage, e.seq), clean.telemetry, noisy.telemetry),
        (lambda e: e.txn_id, clean.modbus, noisy.modbus),
    ):
        n = len(clean_stream)
        unique = len({key(e) for _, e in noisy_stream})
        loss = 1 - unique / n
        duplicates = (len(noisy_stream) - unique) / n
        assert abs(loss - imp.loss) < 0.005, loss
        assert abs(duplicates - imp.duplicate) < 0.0025, duplicates
        delays = [(arrival - e.ts).total_seconds() for arrival, e in noisy_stream]
        assert 0 <= min(delays) and max(delays) <= imp.jitter_s
        arrivals = [arrival for arrival, _ in noisy_stream]
        assert arrivals == sorted(arrivals)


def chlorine(run) -> dict[float, float]:
    """Seconds since start -> reported dosing-stage chlorine."""
    start = run.telemetry[0][1].ts
    return {(e.ts - start).total_seconds(): e.chlorine_mg_l for _, e in run.telemetry if e.stage == Stage.DOSING}


def quiet_config(**changes) -> Config:
    """20 minutes, intake pump running, no operator or engineering traffic, no imperfections."""
    return config(
        duration="20m", plant__initial_level_m=2.0, traffic__operator_writes_per_hour_day=0,
        traffic__operator_writes_per_hour_night=0, maintenance=[], imperfections=CLEAN, **changes,
    )


@lru_cache
def quiet_baseline():
    return chlorine(simulate(quiet_config()))


def write(t: float, register: int, value: int, txn: str = "test-write") -> Command:
    return Command(t, txn, "10.0.1.20", "PLC-2", FunctionCode.WRITE_SINGLE_REGISTER, register, value)


def test_operator_dosing_write_raises_chlorine_after_the_lag():
    run = simulate(quiet_config(), [write(600.5, 40012, 110)])
    assert [e.status for _, e in run.modbus if e.txn_id == "test-write"] == [ModbusStatus.OK]
    base, after = quiet_baseline(), chlorine(run)
    assert all(after[t] == base[t] for t in base if t <= 600)
    assert after[605] - base[605] < 0.1  # the lag: barely moved 5 s later
    assert min(after[t] - base[t] for t in base if t >= 900) > 0.3  # doubled dose, about +0.44 mg/L


@pytest.mark.parametrize("register, value", [(40012, 500), (40099, 60)])
def test_invalid_write_gets_exception_and_has_no_effect(register, value):
    run = simulate(quiet_config(), [write(600.5, register, value)])
    assert [e.status for _, e in run.modbus if e.txn_id == "test-write"] == [ModbusStatus.EXCEPTION]
    assert chlorine(run) == quiet_baseline()


def inside_a_window(cfg: Config, ts: datetime) -> bool:
    return any(WEEKDAYS[ts.weekday()] in w.weekdays and w.start <= ts.time() < w.end for w in cfg.maintenance)


def test_engineering_writes_only_inside_maintenance_windows():
    cfg, run = config(duration="1d"), day_run()
    eng = [e for _, e in run.modbus if str(e.src_ip) == cfg.ip("engineering_workstation")]
    assert len(eng) == 3  # 08:10 window (2 changes) and 20:00 window (1) on Tuesday 2026-12-01
    for e in eng:
        assert e.is_write
        assert inside_a_window(cfg, e.ts)


def test_maintenance_windows_recur_on_their_weekdays():
    # Starts Monday 2027-03-01 00:00, a week long: 7 x 2 morning changes, 5 weekday evening changes.
    cfg = config(start="2027-03-01T00:00:00Z", duration="7d")
    writes = engineering_writes(cfg, np.random.default_rng(0))
    assert len(writes) == 7 * 2 + 5
    assert all(inside_a_window(cfg, cfg.start + timedelta(seconds=round(c.t, 3))) for c in writes)
    other = engineering_writes(cfg, np.random.default_rng(1))
    assert [c.t for c in writes] != [c.t for c in other]  # timing comes from the generator


def test_calibration_drift_changes_only_that_field():
    drift = {"stage": "dosing", "measurement": "chlorine_mg_l", "per_hour": 0.3}
    base = simulate(quiet_config()).telemetry
    drifted = simulate(quiet_config(telemetry__drift=drift)).telemetry
    assert len(base) == len(drifted)
    start = base[0][1].ts
    offsets = []
    for (_, a), (_, b) in zip(base, drifted):
        assert a.model_dump(exclude={"chlorine_mg_l"}) == b.model_dump(exclude={"chlorine_mg_l"})
        if a.stage == Stage.DOSING:
            hours = (a.ts - start).total_seconds() / 3600
            offsets.append(b.chlorine_mg_l - a.chlorine_mg_l)
            assert abs(offsets[-1] - 0.3 * hours) < 0.0011
        else:
            assert a.chlorine_mg_l is b.chlorine_mg_l is None
    assert offsets[-1] > 0.09  # 20 minutes at 0.3 per hour


@pytest.mark.parametrize("changes", [
    {"traffic__day_hours": [22, 6]},
    {"traffic__day_hours": [6, 25]},
    {"safe_bands": {"storage": {"pressure_bar": [3.0, 1.5]}}},
    {"safe_bands": {"intake": {"chlorine_mg_l": [0.2, 1.0]}}},
    {"plant__initial_level_m": 7.0},
    {"maintenance": [{"start": "08:25", "end": "08:10"}]},
    {"maintenance": [{"start": 1200, "end": "20:30"}]},
    {"attacks": [{"type": "command_flood", "rate_multiplyer": 5}]},  # a misspelled key must not be ignored
])
def test_config_rejects_bad_values(changes):
    with pytest.raises(ValidationError):
        config(**changes)


@pytest.mark.parametrize("args, message", [
    (["--config", "missing.yaml"], "cannot read config"),
    (["--config", str(CONFIG), "--duration", "2 hours"], "invalid config"),
])
def test_cli_config_errors_are_one_line_and_exit_2(args, message, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(args + ["--out", str(tmp_path)])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert message in err and err.count("\n") == 1


def test_normal_day_stays_in_safe_bands():
    bands = config().safe_bands
    run = day_run()
    sources = Counter(str(e.src_ip) for _, e in run.modbus if e.is_write)
    assert sources["10.0.1.20"] > 20  # operator writes happen all day
    for _, e in run.telemetry:
        for name, (lo, hi) in bands.get(e.stage, {}).items():
            assert lo <= getattr(e, name) <= hi, (e.ts, name, getattr(e, name))


@pytest.mark.parametrize("level, setpoints, name, expected", [
    (5.0, {}, "inflow", 0),  # automatic: full
    (5.0, {"intake_pump_mode": 2}, "inflow", 35),  # manual on
    (1.0, {}, "inflow", 35),  # automatic: empty
    (1.0, {"intake_pump_mode": 0}, "inflow", 0),
    (3.0, {}, "outflow", 18),
    (3.0, {"outflow_pump_mode": 0}, "outflow", 0),
    (0.1, {}, "outflow", 0),  # the pump must not run dry
    (1.0, {}, "dosing_on", True),
    (1.0, {"dosing_pump_mode": 0}, "dosing_on", False),
])
def test_pumps_follow_their_mode_and_the_tank_level(level, setpoints, name, expected):
    plant = Plant(config(plant__initial_level_m=level).plant)
    plant.setpoints.update(setpoints)
    plant.update(demand_lps=18.0)
    assert getattr(plant, name) == expected


def test_a_full_tank_does_not_rise():
    cfg = config().plant
    plant = Plant(cfg.model_copy(update={"initial_level_m": cfg.tank_height_m}))
    plant.setpoints.update(intake_pump_mode=2, outflow_pump_mode=0)
    plant.update(demand_lps=18.0)
    plant.advance(60)
    assert plant.inflow > 0 and plant.level == cfg.tank_height_m


def test_no_maintenance_write_before_the_run_starts():
    cfg = config(start="2026-12-01T08:15:00Z")  # in the middle of a maintenance window
    writes = [c.t for seed in range(20) for c in engineering_writes(cfg, np.random.default_rng(seed))]
    assert writes and min(writes) >= 0


def test_stopped_flow_reads_exactly_zero():
    stopped = [e for _, e in six_hour_run(True).telemetry if not e.pump_on]
    assert any(e.stage == Stage.INTAKE for e in stopped)
    for e in stopped:
        assert e.inflow_lps in (None, 0) and e.outflow_lps in (None, 0)


class FakeRedis:
    def __init__(self):
        self.entries = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def ping(self):
        pass

    def xadd(self, stream, fields):
        self.entries.append((stream, fields))


def test_live_run_sends_the_events_of_the_batch_run_in_arrival_order():
    cfg = config(duration="5m")
    run, client = simulate(cfg), FakeRedis()
    started = time.monotonic()
    counts = play(Simulation(cfg), client=client, speed=1500)
    assert time.monotonic() - started >= 0.2  # 300 simulated seconds at 1500x
    assert counts == {TELEMETRY_STREAM: len(run.telemetry), MODBUS_STREAM: len(run.modbus)}
    expected = sorted(
        [(a, TELEMETRY_STREAM, e) for a, e in run.telemetry] + [(a, MODBUS_STREAM, e) for a, e in run.modbus],
        key=lambda item: item[0],
    )
    assert [(s, f["event"]) for s, f in client.entries] == [(s, to_json(e)) for _, s, e in expected]
    assert {f["run_id"] for _, f in client.entries} == {run.run_id} == {cfg.default_run_id()}
