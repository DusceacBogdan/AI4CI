"""Tests for the window features (Milestone 2, week 4). Every expected value is worked out by hand."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

from common.reference import load_reference
from common.schemas import ModbusEvent, TelemetryEvent
from features.windows import FeatureBuilder, build_rows, window_start
from simulator.run import Simulation
from tests.test_attacks import FOUR
from tests.test_simulator import CLEAN, CONFIG, config

# A Tuesday. Maintenance runs from 08:10 to 08:25 with dosing_rate_sp = 60 (PLC-2) and level_stop_sp = 410 (PLC-1),
# and on weekdays from 20:00 to 20:30 with dosing_rate_sp = 55.
T0 = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
HMI, OPERATOR, ENGINEER, STRANGER = "10.0.1.10", "10.0.1.20", "10.0.1.30", "10.0.1.99"
DOSING_RATE, LEVEL_STOP = 40012, 40004


def at(s: float) -> datetime:
    return T0 + timedelta(seconds=s)


def command(s, plc="PLC-2", register=DOSING_RATE, value=None, code=None, ip=HMI, status="ok", txn=None, ts=None):
    """A read, or with a value a write, s seconds after T0."""
    ts = ts or at(s)
    return ModbusEvent(ts=ts, txn_id=txn or f"{plc}-{ip}-{register}-{ts.isoformat()}", src_ip=ip, dst_plc=plc,
                       function_code=code or (3 if value is None else 6), register=register, value=value, status=status)


def dosing(s, chlorine=0.5, pump_on=True, **kw):
    values = {"seq": int(s // 5), "inflow_lps": 35.0, "ph": 7.2, "chlorine_mg_l": chlorine, **kw}
    return TelemetryEvent(ts=at(s), stage="dosing", plc_id="PLC-2", pump_on=pump_on, **values)


def rows_of(events, plc="PLC-2", **kw) -> list[dict]:
    return [row.features for row in build_rows(load_reference(CONFIG), events, **kw) if row.plc_id == plc]


def test_windows_start_at_multiples_of_30_s_and_exclude_their_end():
    assert window_start(at(0)) == window_start(at(29.999999)) == T0
    assert window_start(at(30)) == at(30) and window_start(at(-0.000001)) == at(-30)


def test_command_features():
    events = [
        command(1), command(3, status="exception"), command(5),
        command(6, register=40011, ip=STRANGER), command(7, register=40099, ip=STRANGER, status="exception"),
        command(10, value=61, ip=OPERATOR), command(14, value=62, ip=OPERATOR),
        command(24, value=63, ip=ENGINEER, code=16),
        command(2, plc="PLC-1", register=40001),  # another PLC
    ]
    first = rows_of(events)[0]
    expected = {
        "reads": 5, "writes_single": 2, "writes_multiple": 1, "exceptions": 2, "sources": 4,
        "unknown_source_commands": 2, "registers": 3,
        "new_source_registers": 5,  # HMI, operator and engineer on 40012, the stranger on 40011 and 40099
        "write_gap_min_s": 4.0, "unplanned_writes": 3, "in_maintenance": 0,
    }
    assert {name: first[name] for name in expected} == expected
    other = rows_of(events, "PLC-1")[0]
    assert (other["reads"], other["registers"], other["writes_single"], other["write_gap_min_s"]) == (1, 1, 0, 3600.0)


def test_source_register_pairs_are_new_only_once_per_run():
    rows = rows_of([command(1), command(31), command(32, ip=STRANGER), command(95), command(96, ip=STRANGER)])
    assert [row["new_source_registers"] for row in rows] == [1, 1, 0, 0]


def test_write_gap_reaches_back_to_the_last_write_before_the_window():
    def gaps(*times):
        return [row["write_gap_min_s"] for row in rows_of([command(s, value=60) for s in times])]

    assert gaps(10, 95, 115) == [3600.0, 3600.0, 3600.0, 20.0]  # 3600 without a gap to measure
    assert gaps(10, 95) == [3600.0, 3600.0, 3600.0, 85.0]
    assert gaps(10, 3609)[-1] == 3599.0 and gaps(10, 4000)[-1] == 3600.0  # and at most 3600


def test_rejected_commands_count_as_seen_and_as_the_last_write():
    first, second = rows_of([command(10, value=500, status="exception"), command(40, value=60)])
    assert (first["new_source_registers"], second["new_source_registers"]) == (1, 0)
    assert second["write_gap_min_s"] == 30.0


def test_an_older_late_write_does_not_move_the_last_write_back():
    builder = FeatureBuilder(load_reference(CONFIG))
    builder.window(T0, [command(20, value=60)])
    builder.update(command(5, value=61))
    assert builder.window(at(30), [command(40, value=62)])[1].features["write_gap_min_s"] == 20.0


@pytest.mark.parametrize("ts, plc, register, value, unplanned", [
    ("2026-12-01T08:10:00Z", "PLC-2", DOSING_RATE, 60, 0),  # the planned change; the start is inside
    ("2026-12-01T08:24:59.999Z", "PLC-1", LEVEL_STOP, 410, 0),
    ("2026-12-01T08:25:00Z", "PLC-2", DOSING_RATE, 60, 1),  # the end is outside
    ("2026-12-01T08:09:59Z", "PLC-2", DOSING_RATE, 60, 1),
    ("2026-12-01T08:15:00Z", "PLC-2", DOSING_RATE, 61, 1),  # other value
    ("2026-12-01T08:15:00Z", "PLC-2", 40011, 60, 1),  # other register
    ("2026-12-01T20:10:00Z", "PLC-2", DOSING_RATE, 55, 0),  # a weekday
    ("2026-12-05T20:10:00Z", "PLC-2", DOSING_RATE, 55, 1),  # a Saturday, without that maintenance
])
def test_a_write_is_planned_only_with_the_right_time_register_and_value(ts, plc, register, value, unplanned):
    write = command(0, plc, register, value, ts=datetime.fromisoformat(ts.replace("Z", "+00:00")))
    assert rows_of([write], plc)[0]["unplanned_writes"] == unplanned


def test_in_maintenance_needs_an_overlap_and_a_change_for_this_plc():
    events = [command(9.5 * 60), command(25 * 60)]  # rows from 08:09:30 to 08:25:30
    for plc in ("PLC-1", "PLC-2"):
        assert [row["in_maintenance"] for row in rows_of(events, plc)] == [0] + [1] * 30 + [0]
    assert not any(row["in_maintenance"] for row in rows_of(events, "PLC-3"))


def test_setpoint_in_force_is_the_last_accepted_write_or_the_default():
    rows = rows_of([
        command(1), command(2, register=40099, value=7),  # accepted, but not in the register map
        command(40, value=70), command(35, value=65),
        command(50, value=500, status="exception"),
        command(100, value=80, txn="b"), command(100, value=90, txn="a"),  # same ts: the larger id counts as the later
    ])
    assert [row["sp_dosing_rate_sp"] for row in rows] == [55, 70, 70, 80]
    assert {row["sp_dosing_pump_mode"] for row in rows} == {1}
    assert [name for name in rows[0] if name.startswith("sp_")] == ["sp_dosing_pump_mode", "sp_dosing_rate_sp"]


def test_telemetry_features_and_a_silent_window():
    first, second, silent, last = rows_of([
        command(1), dosing(35, 0.4, pump_on=False), dosing(40, 0.6), dosing(45, 0.8), command(91),
    ])
    assert (first["readings"], first["chlorine_mg_l_last"], first["chlorine_mg_l_mean"]) == (0, None, None)
    assert (first["pump_on_last"], first["pump_on_mean"], first["telemetry_age_s"]) == (None, None, None)
    assert (second["readings"], second["chlorine_mg_l_last"], second["telemetry_age_s"]) == (3, 0.8, 15.0)
    assert second["chlorine_mg_l_mean"] == pytest.approx(0.6)
    assert (second["pump_on_last"], second["pump_on_mean"]) == (1, pytest.approx(2 / 3))
    assert (silent["readings"], silent["reads"], silent["sources"]) == (0, 0, 0)
    assert (silent["chlorine_mg_l_last"], silent["chlorine_mg_l_mean"], silent["telemetry_age_s"]) == (0.8, None, 45.0)
    assert last["telemetry_age_s"] == 75.0
    assert "tank_level_m_last" not in first and {"ph_last", "inflow_lps_mean"} <= first.keys()


def test_late_events_change_the_state_only_if_they_are_newer():
    builder = FeatureBuilder(load_reference(CONFIG))
    builder.window(T0, [command(10, value=70), dosing(10, 0.7)])
    builder.update(command(5, value=65))
    builder.update(dosing(5, 0.5))
    row = builder.window(at(30), [])[1].features
    assert (row["sp_dosing_rate_sp"], row["chlorine_mg_l_last"]) == (70, 0.7)
    builder.update(command(20, value=80))
    builder.update(dosing(20, 0.8))
    row = builder.window(at(60), [])[1].features
    assert (row["sp_dosing_rate_sp"], row["chlorine_mg_l_last"], row["telemetry_age_s"]) == (80, 0.8, 70.0)


def test_safe_mode_puts_the_setpoints_at_the_defaults_until_the_next_write():
    events = [command(1, value=70), command(2, "PLC-1", LEVEL_STOP, 390), command(125, value=65), command(155)]
    changes = [("PLC-2", at(40), True), ("PLC-2", at(100), False)]
    rows = rows_of(events, safe_mode=changes)
    assert [row["safe_mode"] for row in rows] == [0, 1, 1, 0, 0, 0]
    assert [row["sp_dosing_rate_sp"] for row in rows] == [70, 55, 55, 55, 65, 65]
    other = rows_of(events, "PLC-1", safe_mode=changes)
    assert {(row["safe_mode"], row["sp_level_stop_sp"]) for row in other} == {(0, 390)}
    assert [row["safe_mode_any"] for row in rows] == [row["safe_mode_any"] for row in other] == [0, 1, 1, 0, 0, 0]


def test_setpoints_in_force_are_those_of_the_simulated_plant():
    cfg = config(seed=41, duration="1h", attacks=FOUR, imperfections=CLEAN, traffic__operator_writes_per_hour_day=60)
    sim, events, real = Simulation(cfg), [], []
    while not sim.done:
        if sim.t == 2650:  # during the malicious setpoint, so the write that restores it is rejected
            sim.set_plc_safe_mode("PLC-2")
        if sim.t == 3000:
            sim.clear_plc_safe_mode("PLC-2")
        events += [event for _, _, event in sim.step()]
        if sim.t % 30 == 0:
            real.append(dict(sim.plant.setpoints))
    rows = build_rows(load_reference(CONFIG), events, [("PLC-2", at(2650), True), ("PLC-2", at(3000), False)])
    in_force = [{k[3:]: v for row in rows[i:i + 3] for k, v in row.features.items() if k.startswith("sp_")}
                for i in range(0, len(rows), 3)]
    assert in_force == real
    assert len(real) == 120 and len({tuple(setpoints.values()) for setpoints in real}) > 20


def test_rows_do_not_depend_on_the_order_or_on_copies_and_fit_into_json():
    rng = random.Random(41)
    events = [dosing(5 * i, rng.random()) for i in range(40)]
    events += [command(rng.uniform(0, 200), value=rng.choice([None, 50, 60]), ip=rng.choice([HMI, OPERATOR]),
                       txn=str(i)) for i in range(100)]
    rows = build_rows(load_reference(CONFIG), events)
    assert [(row.start, row.plc_id) for row in rows] == [
        (at(30 * i), plc) for i in range(7) for plc in ("PLC-1", "PLC-2", "PLC-3")]
    shuffled = events + events[:20]
    rng.shuffle(shuffled)
    assert build_rows(load_reference(CONFIG), shuffled) == rows
    for row in rows:
        assert json.loads(json.dumps(row.features, allow_nan=False)) == row.features
        assert all(type(value) in (int, float, type(None)) for value in row.features.values())
    assert build_rows(load_reference(CONFIG), []) == []


def test_online_code_does_not_import_the_simulator():
    code = "import sys, ingestion.__main__; sys.exit(any(name.startswith('simulator') for name in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], cwd=CONFIG.parents[1]).returncode == 0
