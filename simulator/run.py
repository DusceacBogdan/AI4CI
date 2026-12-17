"""Run the plant, build both event streams, apply imperfections, write or publish.

Randomness: one SeedSequence per run, with a child generator per component
(see COMPONENTS). Adding a component at the end of that tuple later does not
change the numbers any existing component draws.
"""

from __future__ import annotations

import heapq
import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np

from common.schemas import (
    MODBUS_STREAM, PLC_FOR_STAGE, TELEMETRY_STREAM, ModbusEvent, ModbusStatus, Stage, TelemetryEvent,
)
from simulator.config import Config
from simulator.plant import Plant, demand_profile
from simulator.traffic import Command, engineering_writes, hmi_polls, operator_writes

TELEMETRY_INTERVAL_S = 5
COMPONENTS = (
    "demand", "sensors", "hmi", "operator", "engineering",
    "telemetry_imperfections", "modbus_imperfections",
    "attacks",  # imperfections on events of injected (extra) commands
)
FLOWS = ("inflow_lps", "outflow_lps")


def make_rngs(seed: int) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(seed).spawn(len(COMPONENTS))
    return {name: np.random.default_rng(child) for name, child in zip(COMPONENTS, children)}


@dataclass
class Run:
    """One simulation run. Streams hold (arrival_ts, event) pairs in arrival order."""

    run_id: str
    telemetry: list[tuple[datetime, TelemetryEvent]]
    modbus: list[tuple[datetime, ModbusEvent]]


def normal_traffic(cfg: Config, rngs) -> list[Command]:
    return (hmi_polls(cfg, rngs["hmi"]) + operator_writes(cfg, rngs["operator"])
            + engineering_writes(cfg, rngs["engineering"]))


def _report(stage: Stage, values: dict[str, float], t: int, cfg: Config, rng) -> dict[str, float]:
    """True values to sensor readings: Gaussian noise, optional drift, clipped at 0.

    Flow meters have a low-flow cutoff: a flow that is truly 0 reads exactly 0.
    """
    drift = cfg.telemetry.drift
    reported = {}
    for name, true in values.items():
        x = true + rng.normal(0.0, cfg.telemetry.noise_std.get(name, 0.0))
        if drift and drift.stage == stage and drift.measurement == name:
            x += drift.per_hour * t / 3600
        if name in FLOWS and true == 0:
            x = 0.0
        reported[name] = round(max(x, 0.0), 3)
    return reported


def run_plant(cfg: Config, commands: Iterable[Command], rngs) -> tuple[list[TelemetryEvent], list[ModbusEvent]]:
    """Step the plant once per second. Returns both streams in event-time order, clean."""
    plant = Plant(cfg.plant)
    demand = demand_profile(cfg.plant, cfg.start, cfg.duration, rngs["demand"]).tolist()
    pending = sorted(commands, key=lambda c: c.t)  # stable: ties keep source order
    seq = {stage: 0 for stage in Stage}
    telemetry, modbus = [], []
    i = 0
    for t in range(cfg.duration):
        plant.update(demand[t])
        if t % TELEMETRY_INTERVAL_S == 0:
            ts = cfg.start + timedelta(seconds=t)
            for stage, (pump_on, values) in plant.readings().items():
                telemetry.append(TelemetryEvent(
                    ts=ts, seq=seq[stage], stage=stage, plc_id=PLC_FOR_STAGE[stage], pump_on=pump_on,
                    **_report(stage, values, t, cfg, rngs["sensors"]),
                ))
                seq[stage] += 1
        while i < len(pending) and pending[i].t < t + 1:
            c = pending[i]
            i += 1
            if c.busy:
                status = ModbusStatus.EXCEPTION
            else:
                status = plant.handle(c.plc, c.function_code, c.register, c.value)
            modbus.append(ModbusEvent(
                ts=cfg.start + timedelta(seconds=round(c.t, 3)), txn_id=c.txn_id, src_ip=c.src_ip,
                dst_plc=c.plc, function_code=c.function_code, register=c.register, value=c.value,
                status=status,
            ))
        plant.advance(1.0)
    return telemetry, modbus


def degrade(events: list, imp, rng: np.random.Generator) -> list[tuple[datetime, object]]:
    """Loss, duplicates and arrival jitter (section 2.5). Event ts is never changed."""
    n = len(events)
    lost = rng.random(n) < imp.loss
    delay = rng.uniform(0.0, imp.jitter_s, n).tolist()
    duplicated = rng.random(n) < imp.duplicate
    dup_delay = rng.uniform(0.0, imp.jitter_s, n).tolist()
    arrived = []
    for i, e in enumerate(events):
        if lost[i]:
            continue
        arrived.append((e.ts + timedelta(seconds=delay[i]), e))
        if duplicated[i]:
            arrived.append((e.ts + timedelta(seconds=dup_delay[i]), e))
    arrived.sort(key=lambda pair: pair[0])  # stable, so ties keep event order
    return arrived


def simulate(cfg: Config, extra_commands: Iterable[Command] = (), run_id: str | None = None) -> Run:
    """Full run: normal traffic plus extra_commands, physics, then imperfections."""
    rngs = make_rngs(cfg.seed)
    extra = list(extra_commands)
    telemetry, modbus = run_plant(cfg, normal_traffic(cfg, rngs) + extra, rngs)
    # Injected events get their own generator, so adding them does not change
    # which normal events are lost, duplicated or delayed.
    injected = {c.txn_id for c in extra}
    normal = degrade([e for e in modbus if e.txn_id not in injected], cfg.imperfections,
                     rngs["modbus_imperfections"])
    attack = degrade([e for e in modbus if e.txn_id in injected], cfg.imperfections, rngs["attacks"])
    return Run(
        run_id=run_id or f"seed-{cfg.seed}",
        telemetry=degrade(telemetry, cfg.imperfections, rngs["telemetry_imperfections"]),
        modbus=list(heapq.merge(normal, attack, key=lambda pair: pair[0])),
    )


def to_json(event) -> str:
    return json.dumps(event.model_dump(mode="json", by_alias=True), separators=(",", ":"))


def write_jsonl(run: Run, out: Path) -> None:
    """telemetry.jsonl and modbus.jsonl, one event per line, in arrival order."""
    out.mkdir(parents=True, exist_ok=True)
    for name, stream in (("telemetry.jsonl", run.telemetry), ("modbus.jsonl", run.modbus)):
        with open(out / name, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(to_json(event) + "\n" for _, event in stream)


def publish(run: Run, client, speed: float) -> int:
    """XADD both streams to Redis in arrival order on a simulated clock.

    speed is simulated seconds per wall second; 0 or less means no waiting.
    Each entry has two fields: run_id and event (the JSON payload).
    """
    merged = heapq.merge(
        ((arrival, TELEMETRY_STREAM, e) for arrival, e in run.telemetry),
        ((arrival, MODBUS_STREAM, e) for arrival, e in run.modbus),
        key=lambda item: item[0],
    )
    first, wall_start, count = None, time.monotonic(), 0
    for arrival, stream, event in merged:
        first = first or arrival
        if speed > 0:
            wait = (arrival - first).total_seconds() / speed - (time.monotonic() - wall_start)
            if wait > 0:
                time.sleep(wait)
        client.xadd(stream, {"run_id": run.run_id, "event": to_json(event)})
        count += 1
    return count
