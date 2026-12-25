"""Attack injection (Milestone 2, section 2.4).

Attacks are planned completely before the run: each one becomes Commands on
the Modbus stream, plus a Replay when it also falsifies sensor readings. All
random choices come from one seeded generator, so a seed always gives the same
attacks at the same moments. The AttackRecords are the labels. They go to the
attack registry only, never to the event streams.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable

import numpy as np

from common.registers import BY_NAME, REGISTERS
from common.schemas import PLC_FOR_STAGE, PLC_IDS, AttackRecord, AttackType, FunctionCode, Stage
from simulator.plant import Plant
from simulator.traffic import Command, txn_ids

MIN_GAP_S = 600  # between an attack with a drawn start and any other attack
REPLAY_WINDOW_S = 300  # spoofing replays the 5 minutes before it starts
PLACEMENT_TRIES = 1000

RECON_REGISTERS = range(40001, 40051)
RECON_RATE = 10.0  # reads per second
MALICIOUS_DOSING = (75, 200)  # g/h, above every normal value; from about 126 chlorine passes 1.0 mg/L
FLOOD_MULTIPLIER = 50.0  # times the total rate of normal commands

# Per target PLC: the setpoint that spoofing changes, the readings it replays,
# and every setpoint that moves those readings.
SPOOFED = {
    "PLC-2": ("dosing_rate_sp", ("chlorine_mg_l", "ph"), ("dosing_rate_sp", "intake_flow_sp")),
    "PLC-3": ("pressure_sp", ("pressure_bar",), ("pressure_sp",)),
}
STAGE_OF_PLC = {plc: stage for stage, plc in PLC_FOR_STAGE.items()}


@dataclass(frozen=True)
class Replay:
    """From start to end, the sensors of the stage measure earlier values of these fields."""

    stage: Stage
    fields: tuple[str, ...]
    start: float
    end: float


@dataclass
class Plan:
    records: list[AttackRecord]  # in time order
    commands: list[Command]
    replays: list[Replay]


def _accepted_writes(commands: Iterable[Command], name: str) -> list[Command]:
    reg = BY_NAME[name]
    return [c for c in commands
            if c.register == reg.address and c.plc == reg.plc and c.function_code.is_write
            and not c.busy and reg.lo <= c.value <= reg.hi]


def setpoint_at(commands: Iterable[Command], name: str, t: float) -> int:
    """Value of a setpoint at time t: the last accepted write so far, else the register default.

    With normal commands only, this is the true value outside of attacks: after
    every attack, the setpoint has the last normal value again.
    """
    writes = [c for c in _accepted_writes(commands, name) if c.t <= t]
    return max(writes, key=lambda c: c.t).value if writes else BY_NAME[name].default


def _unknown_host(cfg, rng) -> str:
    known = {str(a.ip) for a in cfg.assets}
    return str(rng.choice([ip for ip in (f"10.0.1.{i}" for i in range(2, 255)) if ip not in known]))


def _burst_times(start: float, end: float, rate: float, rng) -> list[float]:
    """Evenly spaced times at this rate, each moved by up to one interval."""
    n = max(1, round((end - start) * rate))
    return (start + (np.arange(n) + rng.random(n)) * (end - start) / n).tolist()


def _chlorine_settle_s(cfg) -> float:
    """Time for chlorine to settle after a change, while water flows. After 5 lags, 99% is done."""
    return 5 * cfg.plant.chlorine_lag_s


def _write_code(cfg, src_ip: str) -> FunctionCode:
    """The engineering workstation always writes with FC 16, every other host with FC 6."""
    engineering = {str(a.ip) for a in cfg.assets if a.role == "engineering_workstation"}
    return (FunctionCode.WRITE_MULTIPLE_REGISTERS if src_ip in engineering
            else FunctionCode.WRITE_SINGLE_REGISTER)


def _write_and_restore(cfg, spec, name, value, start, restore_at, writes, rng):
    """Change one setpoint at start and put the last normal value back at restore_at (None: never)."""
    reg = BY_NAME[name]
    if not reg.lo <= value <= reg.hi:
        raise ValueError(f"value {value} is outside the range of {name}, {reg.lo} to {reg.hi}")
    src_ip = str(spec.src_ip or cfg.ip("operator_station"))
    restored = None if restore_at is None else setpoint_at(writes, name, restore_at)
    planned = [(start, value)] + ([] if restore_at is None else [(restore_at, restored)])
    commands = [Command(t, txn, src_ip, reg.plc, _write_code(cfg, src_ip), reg.address, v)
                for (t, v), txn in zip(planned, txn_ids(rng, len(planned)))]
    return src_ip, commands, {
        "setpoint": name, "register": reg.address, "value": value,
        "previous_value": setpoint_at(writes, name, start), "restored_value": restored,
        "restored_after_s": None if restore_at is None else round(restore_at - start, 3),
    }


# One function per attack type. Each returns (target PLC, source IP, end, commands, parameters).

def reconnaissance(cfg, spec, start, end, writes, rng):
    """An unknown host sweeps the register space with reads. Most registers do not exist."""
    plc = spec.target or str(rng.choice(sorted(PLC_IDS)))
    src_ip = str(spec.src_ip or _unknown_host(cfg, rng))
    times = _burst_times(start, end, RECON_RATE, rng)
    commands = [Command(t, txn, src_ip, plc, FunctionCode.READ_HOLDING_REGISTERS,
                        RECON_REGISTERS[i % len(RECON_REGISTERS)])
                for i, (t, txn) in enumerate(zip(times, txn_ids(rng, len(times))))]
    return plc, src_ip, end, commands, {
        "first_register": RECON_REGISTERS[0], "last_register": RECON_REGISTERS[-1],
        "rate_per_s": RECON_RATE, "commands": len(commands),
    }


def malicious_setpoint(cfg, spec, start, end, writes, rng):
    """A compromised operator station raises the chlorine dose to a value the PLC accepts.

    A normal write to the same setpoint removes the attacker's value. Then the
    attack is over, with nothing left to restore.
    """
    name, (lo, hi) = "dosing_rate_sp", MALICIOUS_DOSING
    value = int(rng.integers(lo, hi + 1)) if spec.value is None else spec.value
    overwritten_at = min((c.t for c in _accepted_writes(writes, name) if start < c.t < end), default=None)
    src_ip, commands, parameters = _write_and_restore(
        cfg, spec, name, value, start, end if overwritten_at is None else None, writes, rng)
    return "PLC-2", src_ip, overwritten_at or end, commands, {
        **parameters, "overwritten": overwritten_at is not None,
    }


def sensor_spoofing(cfg, spec, start, end, writes, rng):
    """A normal-looking write moves the process while the sensors show an earlier state (see Replay).

    The setpoint is restored before the replay ends, early enough for the
    process to be back at its old value when the true readings return.
    """
    plc = spec.target or "PLC-2"
    name, fields, _ = SPOOFED[plc]
    settle = _chlorine_settle_s(cfg) if plc == "PLC-2" else 1.0  # pressure follows at once
    if end - start <= settle:
        raise ValueError(f"duration must be longer than {settle:g} s, the time the process needs to recover")
    value = spec.value
    if value is None:  # a normal operator value, at least half the range away from the current one
        current, (lo, hi) = setpoint_at(writes, name, start), BY_NAME[name].operator_range
        value = int(rng.choice([v for v in range(lo, hi + 1) if abs(v - current) >= (hi - lo) / 2]))
    src_ip, commands, parameters = _write_and_restore(
        cfg, spec, name, value, start, end - settle, writes, rng)
    return plc, src_ip, end, commands, {
        **parameters, "replayed_fields": list(fields), "replay_window_s": REPLAY_WINDOW_S,
    }


def command_flood(cfg, spec, start, end, writes, rng):
    """An unknown host rewrites one PLC's registers with their current values, very fast."""
    plc = spec.target or str(rng.choice(sorted(PLC_IDS)))
    src_ip = str(spec.src_ip or _unknown_host(cfg, rng))
    multiplier = spec.rate_multiplier or FLOOD_MULTIPLIER
    rate = multiplier * len(PLC_FOR_STAGE) / cfg.traffic.hmi_poll_s
    registers = [r for r in REGISTERS if r.plc == plc]
    times = _burst_times(start, end, rate, rng)
    commands = []
    for i, (t, txn) in enumerate(zip(times, txn_ids(rng, len(times)))):
        reg = registers[i % len(registers)]
        commands.append(Command(t, txn, src_ip, plc, _write_code(cfg, src_ip), reg.address,
                                setpoint_at(writes, reg.name, t)))
    return plc, src_ip, end, commands, {
        "rate_multiplier": multiplier, "rate_per_s": rate, "commands": len(commands),
        "registers": [r.address for r in registers],
    }


ATTACKS = {  # type: (function, range the default duration is drawn from, in seconds)
    AttackType.RECONNAISSANCE: (reconnaissance, (30, 90)),
    AttackType.MALICIOUS_SETPOINT: (malicious_setpoint, (15 * 60, 25 * 60)),
    AttackType.SENSOR_SPOOFING: (sensor_spoofing, (15 * 60, 20 * 60)),
    AttackType.COMMAND_FLOOD: (command_flood, (30, 90)),
}


def _intake_runs(cfg, writes: list[Command], demand: list[float]) -> list[bool]:
    """Whether the intake pump runs in each second: a dry run of the plant with normal traffic.

    No attack type changes when the pump runs, so this also holds for the run with attacks.
    """
    plant, pending, runs = Plant(cfg.plant), deque(sorted(writes, key=lambda c: c.t)), []
    for t, demand_lps in enumerate(demand):
        plant.update(demand_lps)
        runs.append(plant.intake_on)
        while pending and pending[0].t < t + 1:
            c = pending.popleft()
            plant.handle(c.plc, c.function_code, c.register, c.value)
        plant.advance(1.0)
    return runs


def _place(cfg, writes: list[Command], demand: list[float], rng) -> list[tuple[float, float, int]]:
    """(start, end, index in cfg.attacks) of every attack, in time order, without overlaps.

    Attacks with a start in the config go first and are taken as given. The
    others get a random start, drawn again until it is at least MIN_GAP_S away
    from every placed attack and, for attacks on the process, until the attack
    has a real and undisturbed effect: water flows while the dosing setpoint
    is changed (else it does nothing), and no normal write moves the same
    readings. For spoofing this includes the history that is replayed. Chlorine
    also gets time to settle: before that history, so that no ramp is replayed,
    and after a malicious setpoint, so that it is back to normal soon after the label ends.
    """
    placed: list[tuple[float, float, int]] = []
    offset = int(rng.integers(1, 1000)) / 1000  # so given starts do not stand out as whole seconds
    intake_runs = None

    def overlaps(start, end, gap):
        return any(start < e + gap and s < end + gap for s, e, _ in placed)

    for i, spec in sorted(enumerate(cfg.attacks), key=lambda item: item[1].start is None):
        where = f"attacks.{i} ({spec.type.value})"
        length = spec.duration or round(rng.uniform(*ATTACKS[spec.type][1]), 3)
        history = REPLAY_WINDOW_S if spec.type == AttackType.SENSOR_SPOOFING else 0
        last = cfg.duration - 1 - length  # the command sent at the end must still run
        if spec.start is not None:
            if not history <= spec.start <= last:
                needs = f" after {history} s of history" if history else ""
                raise ValueError(f"{where}: {length} s from {spec.start} s do not fit "
                                 f"inside the {cfg.duration} s run{needs}")
            start = spec.start + offset
            if overlaps(start, start + length, 0):
                raise ValueError(f"{where}: overlaps another attack")
            placed.append((start, round(start + length, 3), i))
            continue

        target, names = spec.target or "PLC-2", ()  # setpoints that nobody else may write meanwhile
        if spec.type == AttackType.MALICIOUS_SETPOINT:
            names = ("dosing_rate_sp",)
        elif spec.type == AttackType.SENSOR_SPOOFING:
            names = SPOOFED[target][2]
        registers = {(BY_NAME[name].plc, BY_NAME[name].address) for name in names}
        disturbing = [c.t for c in writes if (c.plc, c.register) in registers]
        needs_flow = bool(names) and target == "PLC-2"
        if needs_flow and intake_runs is None:
            intake_runs = _intake_runs(cfg, writes, demand)
        settle = math.ceil(_chlorine_settle_s(cfg)) if needs_flow else 0
        before, after = (history + settle, 0) if history else (0, settle)

        for _ in range(PLACEMENT_TRIES if before <= last else 0):
            start = round(rng.uniform(before, last), 3)
            end = round(start + length, 3)
            if (not overlaps(start, end, MIN_GAP_S)
                    and not any(start - before <= t <= end for t in disturbing)
                    and (not needs_flow or all(intake_runs[int(start) - before:int(end) + after + 1]))):
                placed.append((start, end, i))
                break
        else:
            conditions = (f", no normal write to {' or '.join(names)}" if names else "") + (
                " and the intake pump running" if needs_flow else "")
            raise ValueError(f"{where}: no room for {length} s in the {cfg.duration} s run "
                             f"with {MIN_GAP_S} s between attacks{conditions}")
    return sorted(placed)


def plan_attacks(cfg, normal: Iterable[Command], demand: list[float], rng: np.random.Generator,
                 run_id: str) -> Plan:
    """Everything the configured attacks will do. Raises ValueError when they cannot be placed."""
    plan = Plan([], [], [])
    if not cfg.attacks:
        return plan
    writes = [c for c in normal if c.function_code.is_write]
    for n, (start, end, i) in enumerate(_place(cfg, writes, demand, rng), 1):
        spec = cfg.attacks[i]
        try:
            plc, src_ip, end, commands, parameters = ATTACKS[spec.type][0](cfg, spec, start, end, writes, rng)
        except ValueError as exc:
            raise ValueError(f"attacks.{i} ({spec.type.value}): {exc}") from None
        plan.commands += commands
        if spec.type == AttackType.SENSOR_SPOOFING:
            plan.replays.append(Replay(STAGE_OF_PLC[plc], SPOOFED[plc][1], start, end))
        start_ts, end_ts = (cfg.start + timedelta(seconds=round(t, 3)) for t in (start, end))
        plan.records.append(AttackRecord(
            attack_id=f"{run_id}-attack-{n}", run_id=run_id, attack_type=spec.type, start_ts=start_ts,
            end_ts=end_ts, target_plc=plc, src_ip=src_ip, parameters=parameters,
        ))
    return plan
