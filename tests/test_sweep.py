"""Tests for the sweep runs that train M2."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from common.reference import load_reference
from common.registers import BY_ADDRESS, BY_NAME, REGISTERS
from etl.snapshots import load_snapshot, make_table
from etl.splits import Split, build_split, simulate_run
from etl.sweep import run_sweep, sweep_plan
from features.windows import build_rows
from simulator.run import Simulation
from tests.test_attacks import ROOT
from tests.test_simulator import CONFIG, config


def test_every_planned_change_lies_at_the_start_of_a_window():
    cfg = config(seed=41, duration="60d")  # long enough to draw both ends of every register
    commands, safe_mode = sweep_plan(cfg)
    steps = defaultdict(list)  # register -> (window, value)
    for c in commands:
        assert c.t % 30 < 1  # the first second of the window
        steps[BY_ADDRESS[c.plc, c.register].name].append((c.t // 30, c.value))
    assert set(steps) == set(BY_NAME)
    for name, changes in steps.items():
        register, (windows, values) = BY_NAME[name], map(np.array, zip(*changes))
        gaps = np.diff([0, *windows])
        assert gaps.min() >= 10 and gaps.max() <= 30  # 5 to 15 minutes
        assert values.min() == register.lo and values.max() == register.hi  # far outside the operator range
        if register.operator_range:
            low, high = register.operator_range
            assert 0.4 < ((values >= low) & (values <= high)).mean() < 0.8
        else:  # a pump mode
            assert 0.6 < (values == register.default).mean() < 1

    times = [(ts - cfg.start).total_seconds() / 30 for _, ts, _ in safe_mode]
    assert all(t == int(t) for t in times) and [on for *_, on in safe_mode] == [True, False] * (len(times) // 2)
    assert {plc for plc, *_ in safe_mode} == {"PLC-1", "PLC-2", "PLC-3"}
    assert all(on[0] == off[0] for on, off in zip(safe_mode[::2], safe_mode[1::2]))  # one PLC at a time
    lengths, pauses = np.diff(times)[::2], np.diff([0, *times])[::2]
    assert 10 <= lengths.min() and lengths.max() <= 40 and 40 <= pauses.min() and pauses.max() <= 120


def test_setpoints_and_safe_mode_in_the_features_are_those_of_the_plant(monkeypatch):
    cfg, truth, step = config(seed=42, duration="8h", imperfections__loss=0), [], Simulation.step
    safe_since = {0: set()}  # second -> the PLCs in safe mode from then on

    def observe(sim):
        if sim.plant.safe_mode != list(safe_since.values())[-1]:
            safe_since[sim.t] = {*sim.plant.safe_mode}
        arrived = step(sim)
        if sim.t % 30 == 0:
            truth.append(({**sim.plant.setpoints}, {*sim.plant.safe_mode}))
        return arrived

    monkeypatch.setattr(Simulation, "step", observe)
    run, safe_mode = run_sweep(cfg)
    rows = build_rows(load_reference(CONFIG), [e for _, e in run.telemetry + run.modbus], safe_mode)
    table = make_table(run.run_id, rows, run.attacks)
    assert table.num_rows == 3 * len(truth) == 3 * 960 and not run.attacks
    for row, (setpoints, safe) in zip(table.to_pylist(), truth * 3):  # the rows are sorted by PLC and time
        for r in REGISTERS:
            assert row[f"sp_{r.name}"] == (setpoints[r.name] if r.plc == row["plc_id"] else None)
        assert (row["safe_mode"], row["safe_mode_any"]) == (row["plc_id"] in safe, bool(safe))
    assert {plc for _, safe in truth for plc in safe} == {"PLC-1", "PLC-2", "PLC-3"}
    assert len(safe_since) == 1 + len(safe_mode) and all(t % 30 == 0 for t in safe_since)  # at the start of a window


def test_a_sweep_is_built_twice_with_the_same_result(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    scenario = tmp_path / "s.yaml"
    scenario.write_text(json.dumps({"duration": "2h", "imperfections": {"loss": 0}}))  # JSON is valid YAML
    split = Split(first_seed=41, last_seed=41, scenario=str(scenario), sweep=True)
    build_split("small", split, tmp_path)
    table, attacks, manifest = load_snapshot(tmp_path / "small")
    run_id, again, _ = simulate_run(split, 41)
    assert table == again and attacks == [] and manifest["sweep"] is True and manifest["run_ids"] == [run_id]
    assert {0, 1} == set(table["safe_mode_any"].to_pylist())  # simulate_run() passes the safe mode on
    plain = split.model_copy(update={"sweep": False})
    assert simulate_run(plain, 41)[1] != table  # the same settings without the steps
    assert simulate_run(split, 42)[1]["sp_dosing_rate_sp"] != table["sp_dosing_rate_sp"]
