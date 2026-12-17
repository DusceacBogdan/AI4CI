"""Normal Modbus traffic (Milestone 2, section 2.3).

Each source turns into a list of Commands. The run loop applies them to the
plant in time order, so writes change the physics. Attacks (week 3) can add
their own Commands to the same list.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

from common.schemas import PLC_FOR_STAGE, FunctionCode
from simulator.config import WEEKDAYS
from simulator.plant import BY_NAME, REGISTERS

OPERATOR_SETPOINTS = [r for r in REGISTERS if r.operator_range]
HMI_PLC_OFFSET_S = 0.05  # the HMI polls PLC-1, PLC-2, PLC-3 one after another


@dataclass(frozen=True)
class Command:
    t: float  # seconds since the start of the run
    txn_id: str
    src_ip: str
    plc: str
    function_code: FunctionCode
    register: int
    value: Optional[int] = None  # None for reads
    busy: bool = False  # the PLC answers with an exception ("PLC busy") and does nothing


def txn_ids(rng: np.random.Generator, n: int) -> list[str]:
    """n random 64-bit transaction ids as hex, drawn from the source's own generator."""
    raw = rng.bytes(8 * n)
    return [raw[8 * i: 8 * i + 8].hex() for i in range(n)]


def hmi_polls(cfg, rng: np.random.Generator) -> list[Command]:
    """FC 3 reads of each PLC's register block every hmi_poll_s, with jitter.

    A small share (hmi_exception_rate) gets a "PLC busy" exception, so normal
    traffic has exceptions too.
    """
    ip, period = cfg.ip("hmi"), cfg.traffic.hmi_poll_s
    base = np.arange(0.0, cfg.duration, period)
    commands = []
    for i, plc in enumerate(PLC_FOR_STAGE.values()):
        times = base + i * HMI_PLC_OFFSET_S + rng.uniform(0.0, cfg.traffic.hmi_jitter_s, len(base))
        first_register = min(r.address for r in REGISTERS if r.plc == plc)
        busy = (rng.random(len(base)) < cfg.traffic.hmi_exception_rate).tolist()
        commands += [
            Command(t, txn, ip, plc, FunctionCode.READ_HOLDING_REGISTERS, first_register, busy=b)
            for t, txn, b in zip(times.tolist(), txn_ids(rng, len(base)), busy)
            if t < cfg.duration
        ]
    return commands


def operator_writes(cfg, rng: np.random.Generator) -> list[Command]:
    """FC 6 setpoint changes as a Poisson process, faster in the day shift.

    Bernoulli trials per second approximate the Poisson process; the rates are
    a few per hour, so two writes in one second practically never happen.
    """
    tr, n = cfg.traffic, cfg.duration
    seconds_of_day = cfg.start.hour * 3600 + cfg.start.minute * 60 + cfg.start.second
    hour = (seconds_of_day + np.arange(n)) // 3600 % 24
    is_day = (hour >= tr.day_hours[0]) & (hour < tr.day_hours[1])
    rate = np.where(is_day, tr.operator_writes_per_hour_day, tr.operator_writes_per_hour_night) / 3600
    seconds = np.flatnonzero(rng.random(n) < rate)
    offsets = rng.random(len(seconds))
    picks = rng.integers(0, len(OPERATOR_SETPOINTS), len(seconds))
    ip = cfg.ip("operator_station")
    commands = []
    for second, offset, pick, txn in zip(seconds.tolist(), offsets.tolist(), picks.tolist(),
                                         txn_ids(rng, len(seconds))):
        reg = OPERATOR_SETPOINTS[pick]
        lo, hi = reg.operator_range
        value = int(rng.integers(lo, hi + 1))
        commands.append(Command(second + offset, txn, ip, reg.plc,
                                FunctionCode.WRITE_SINGLE_REGISTER, reg.address, value))
    return commands


def engineering_writes(cfg, rng: np.random.Generator) -> list[Command]:
    """Planned setpoint changes from the maintenance schedule, as FC 16 writes.

    Each window recurs on its weekdays. Its changes are made in order, at
    random times inside every occurrence that overlaps the run. The schema
    carries one register and one value per event, so each FC 16 write covers
    a single register (quantity 1).
    """
    ip = cfg.ip("engineering_workstation")
    end = cfg.start + timedelta(seconds=cfg.duration)
    commands = []
    day = cfg.start.date()
    while day <= end.date():
        for window in cfg.maintenance:
            if WEEKDAYS[day.weekday()] not in window.weekdays or not window.changes:
                continue
            w_start = datetime.combine(day, window.start, cfg.start.tzinfo)
            w_end = datetime.combine(day, window.end, cfg.start.tzinfo)
            if w_end <= cfg.start or w_start >= end:
                continue
            offset = (w_start - cfg.start).total_seconds()
            length = (w_end - w_start).total_seconds()
            # last second left out, so rounding ts to ms cannot land on the window end
            times = offset + np.sort(rng.uniform(0.0, length - 1.0, len(window.changes)))
            for change, t, txn in zip(window.changes, times.tolist(), txn_ids(rng, len(window.changes))):
                if 0 <= t < cfg.duration:
                    reg = BY_NAME[change.setpoint]
                    commands.append(Command(t, txn, ip, reg.plc, FunctionCode.WRITE_MULTIPLE_REGISTERS,
                                            reg.address, change.value))
        day += timedelta(days=1)
    return commands
