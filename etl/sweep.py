"""Sweep runs: a day without attacks in which every setpoint is stepped far beyond the operator range and safe mode
is switched on and off (Milestone 2, section 5.2). M2 learns the physics from them.

Every planned change happens at the start of a window, because a simulated action starts there too. The normal
traffic, with its few operator writes at any moment, goes on.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from common.registers import REGISTERS
from common.schemas import MODBUS_STREAM, PLC_IDS, TELEMETRY_STREAM, FunctionCode
from features.windows import WINDOW
from simulator.config import Config
from simulator.run import Run, Simulation
from simulator.traffic import Command, txn_ids

WINDOW_S = int(WINDOW.total_seconds())
SafeModeChange = tuple[str, datetime, bool]  # as build_rows() takes it: (PLC, time, on)


def sweep_plan(cfg: Config) -> tuple[list[Command], list[SafeModeChange]]:
    """The setpoint writes and the safe mode changes of a run. cfg.start must be the start of a window."""
    rng = np.random.default_rng([cfg.seed, 7])  # not one of the generators of the simulator

    def windows(low: int, high: int) -> int:
        """Seconds of low to high whole windows."""
        return WINDOW_S * int(rng.integers(low, high + 1))

    steps = []
    for register in REGISTERS:
        t = 0
        while (t := t + windows(10, 30)) < cfg.duration:  # 5 to 15 minutes
            value = int(rng.integers(register.lo, register.hi + 1))
            if register.operator_range and rng.random() < 0.5:
                low, high = register.operator_range
                value = int(rng.integers(low, high + 1))
            if register.name.endswith("_mode") and rng.random() < 0.85:
                value = register.default
            steps.append((t + float(rng.random()), register, value))  # within the first second of the window
    source = cfg.ip("engineering_workstation")
    commands = [Command(t, txn, source, r.plc, FunctionCode.WRITE_MULTIPLE_REGISTERS, r.address, value)
                for (t, r, value), txn in zip(steps, txn_ids(rng, len(steps)))]

    safe_mode, end = [], 0
    while True:  # one PLC at a time
        begin = end + windows(40, 120)  # 20 to 60 minutes
        end = begin + windows(10, 40)  # 5 to 20 minutes
        if end >= cfg.duration:
            return commands, safe_mode
        plc = str(rng.choice(sorted(PLC_IDS)))
        safe_mode += [(plc, cfg.start + timedelta(seconds=t), on) for t, on in ((begin, True), (end, False))]


def run_sweep(cfg: Config) -> tuple[Run, list[SafeModeChange]]:
    """The finished run, and its safe mode changes for build_rows(): the events do not show them."""
    commands, safe_mode = sweep_plan(cfg)
    sim, streams = Simulation(cfg, commands), {TELEMETRY_STREAM: [], MODBUS_STREAM: []}
    changes = {(ts - cfg.start).total_seconds(): (plc, on) for plc, ts, on in safe_mode}
    while not sim.done:
        if sim.t in changes:
            plc, on = changes[sim.t]
            (sim.set_plc_safe_mode if on else sim.clear_plc_safe_mode)(plc)
        for arrival, stream, event in sim.step():
            streams[stream].append((arrival, event))
    return Run(sim.run_id, streams[TELEMETRY_STREAM], streams[MODBUS_STREAM], sim.attacks), safe_mode
