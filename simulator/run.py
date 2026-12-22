"""Run the plant one simulated second at a time and send out both event streams.

Randomness: one SeedSequence per run, with a child generator per component
(see COMPONENTS). Adding a component at the end of that tuple later does not
change the numbers any existing component draws. The fate of every event
(lost, delayed, duplicated) is drawn before the run, so an action that drops
one command changes nothing for the other events.
"""

from __future__ import annotations

import heapq
import json
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from ipaddress import IPv4Address
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from common.schemas import (
    MODBUS_STREAM, PLC_FOR_STAGE, PLC_IDS, TELEMETRY_STREAM, AttackRecord, ModbusEvent, ModbusStatus,
    Stage, TelemetryEvent,
)
from simulator.attacks import REPLAY_WINDOW_S, plan_attacks
from simulator.config import Config
from simulator.plant import Plant, demand_profile
from simulator.traffic import Command, engineering_writes, hmi_polls, operator_writes

TELEMETRY_INTERVAL_S = 5
COMPONENTS = (
    "demand", "sensors", "hmi", "operator", "engineering",
    "telemetry_imperfections", "modbus_imperfections",
    "attacks",  # imperfections on events of injected commands (attacks and extra_commands)
    "attack_plan",  # attack timing, targets, values and txn_ids
)
FLOWS = ("inflow_lps", "outflow_lps")
FILES = {TELEMETRY_STREAM: "telemetry.jsonl", MODBUS_STREAM: "modbus.jsonl"}

Arrival = tuple[datetime, str, object]  # (arrival_ts, stream name, event)


def make_rngs(seed: int) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(seed).spawn(len(COMPONENTS))
    return {name: np.random.default_rng(child) for name, child in zip(COMPONENTS, children)}


@dataclass
class Run:
    """One finished run. Streams hold (arrival_ts, event) pairs in arrival order."""

    run_id: str
    telemetry: list[tuple[datetime, TelemetryEvent]]
    modbus: list[tuple[datetime, ModbusEvent]]
    attacks: list[AttackRecord]  # labels, never part of the streams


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


def draw_fates(n: int, imp, rng: np.random.Generator) -> list[tuple[float, ...]]:
    """Loss, duplicates and arrival jitter (section 2.5) for n events.

    Each fate lists the arrival delay of every copy: none when the event is
    lost, two when it is duplicated. Event ts is never changed.
    """
    lost = rng.random(n) < imp.loss
    delay = rng.uniform(0.0, imp.jitter_s, n).tolist()
    duplicated = rng.random(n) < imp.duplicate
    dup_delay = rng.uniform(0.0, imp.jitter_s, n).tolist()
    return [() if lost[i] else (delay[i], dup_delay[i]) if duplicated[i] else (delay[i],) for i in range(n)]


class Simulation:
    """A run that advances one simulated second per step().

    Actions may come from another thread, so step() and the actions share a
    lock. An action applies from the next simulated second.
    """

    def __init__(self, cfg: Config, extra_commands: Iterable[Command] = (), run_id: Optional[str] = None):
        self.cfg = cfg
        self.run_id = run_id or cfg.default_run_id()
        self.t = 0  # the next second to simulate
        self.plant = Plant(cfg.plant)
        self.blocked: set[str] = set()
        self._lock = threading.Lock()

        rngs = make_rngs(cfg.seed)
        self._sensors = rngs["sensors"]
        self._demand = demand_profile(cfg.plant, cfg.start, cfg.duration, rngs["demand"]).tolist()
        normal = normal_traffic(cfg, rngs)
        plan = plan_attacks(cfg, normal, self._demand, rngs["attack_plan"], self.run_id)
        self.attacks = plan.records
        self.replays = plan.replays
        # True values of the last replay window per stage.
        self._history = {stage: deque(maxlen=REPLAY_WINDOW_S // TELEMETRY_INTERVAL_S) for stage in Stage}

        ticks = len(range(0, cfg.duration, TELEMETRY_INTERVAL_S))
        self._telemetry_fates = draw_fates(ticks * len(Stage), cfg.imperfections, rngs["telemetry_imperfections"])
        # Injected events get their own generator, so adding them does not change
        # which normal events are lost, duplicated or delayed.
        injected = [*plan.commands, *extra_commands]
        self._pending = deque(sorted(
            self._with_fates(normal, 1, rngs["modbus_imperfections"])
            + self._with_fates(injected, 2, rngs["attacks"]),
            key=lambda item: item[0].t,  # stable: ties keep source order
        ))
        # Events on their way, as a heap of (arrival, source, index, copy, stream, event).
        # Source and index break ties: telemetry, then normal commands, then injected ones.
        self._in_flight: list[tuple] = []

    def _with_fates(self, commands: list[Command], source: int, rng) -> list[tuple]:
        commands = sorted((c for c in commands if c.t < self.cfg.duration), key=lambda c: c.t)
        fates = draw_fates(len(commands), self.cfg.imperfections, rng)
        return [(c, source, i, fate) for i, (c, fate) in enumerate(zip(commands, fates))]

    @property
    def done(self) -> bool:
        return self.t >= self.cfg.duration

    def step(self) -> list[Arrival]:
        """Simulate one second. Returns the events that have arrived by its end, in arrival order.

        The last step also returns the events still on their way.
        """
        with self._lock:
            t = self.t
            self.plant.update(self._demand[t])
            if t % TELEMETRY_INTERVAL_S == 0:
                self._send_telemetry(t)
            while self._pending and self._pending[0][0].t < t + 1:
                self._execute(*self._pending.popleft())
            self.plant.advance(1.0)
            self.t += 1
            # Later events have ts >= self.t, so nothing can still arrive before that.
            now = self.cfg.start + timedelta(seconds=self.t)
            arrived = []
            while self._in_flight and (self.done or self._in_flight[0][0] < now):
                item = heapq.heappop(self._in_flight)
                arrived.append((item[0], item[4], item[5]))
            return arrived

    def _send(self, stream: str, event, source: int, index: int, fate: tuple[float, ...]) -> None:
        for copy, delay in enumerate(fate):
            heapq.heappush(self._in_flight, (event.ts + timedelta(seconds=delay), source, index, copy, stream, event))

    def _send_telemetry(self, t: int) -> None:
        ts, seq = self.cfg.start + timedelta(seconds=t), t // TELEMETRY_INTERVAL_S
        for i, (stage, (pump_on, values)) in enumerate(self.plant.readings().items(), seq * len(Stage)):
            self._replay(stage, values, t)
            event = TelemetryEvent(ts=ts, seq=seq, stage=stage, plc_id=PLC_FOR_STAGE[stage], pump_on=pump_on,
                                   **_report(stage, values, t, self.cfg, self._sensors))
            self._send(TELEMETRY_STREAM, event, 0, i, self._telemetry_fates[i])

    def _replay(self, stage: Stage, values: dict[str, float], t: int) -> None:
        """During a spoofing attack, put earlier true values in place of the falsified fields.

        This happens before sensor noise is added, so no reading is an exact
        copy of an earlier one. The history holds one replay window and gets the
        replayed values too, so its oldest entry repeats the window in a loop.
        """
        history = self._history[stage]
        for replay in self.replays:
            if replay.stage == stage and replay.start <= t < replay.end:
                values.update({name: history[0][name] for name in replay.fields})
        history.append(values)

    def _execute(self, c: Command, source: int, index: int, fate: tuple[float, ...]) -> None:
        if c.src_ip in self.blocked:
            return
        if c.busy:
            status = ModbusStatus.EXCEPTION
        else:
            status = self.plant.handle(c.plc, c.function_code, c.register, c.value)
        event = ModbusEvent(
            ts=self.cfg.start + timedelta(seconds=round(c.t, 3)), txn_id=c.txn_id, src_ip=c.src_ip,
            dst_plc=c.plc, function_code=c.function_code, register=c.register, value=c.value,
            status=status,
        )
        self._send(MODBUS_STREAM, event, source, index, fate)

    # Actions (Milestone 2, section 1). All of them can be repeated safely.

    def block_source(self, src_ip: str) -> None:
        """Drop commands from this source before they reach a PLC."""
        with self._lock:
            self.blocked.add(str(IPv4Address(src_ip)))

    def unblock_source(self, src_ip: str) -> None:
        with self._lock:
            self.blocked.discard(str(IPv4Address(src_ip)))

    def set_plc_safe_mode(self, plc_id: str) -> None:
        """Freeze the PLC's setpoints at safe values. Water output drops meanwhile."""
        if plc_id not in PLC_IDS:
            raise ValueError(f"unknown PLC {plc_id!r}")
        with self._lock:
            self.plant.enter_safe_mode(plc_id)

    def clear_plc_safe_mode(self, plc_id: str) -> None:
        """Accept writes again. The safe values stay until someone writes new ones."""
        with self._lock:
            self.plant.safe_mode.discard(plc_id)

    def state(self) -> dict:
        """What the control API may show. Never add plant values or attack information here:
        the online system reads it, and it must find attacks from the two streams alone."""
        with self._lock:
            return {
                "run_id": self.run_id,
                "sim_time": self.cfg.start + timedelta(seconds=self.t),
                "blocked_sources": sorted(self.blocked),
                "safe_mode_plcs": sorted(self.plant.safe_mode),
            }


def simulate(cfg: Config, extra_commands: Iterable[Command] = (), run_id: Optional[str] = None) -> Run:
    """Full run in one call: normal traffic, attacks from the config and extra_commands."""
    sim = Simulation(cfg, extra_commands, run_id)
    streams = {TELEMETRY_STREAM: [], MODBUS_STREAM: []}
    while not sim.done:
        for arrival, stream, event in sim.step():
            streams[stream].append((arrival, event))
    return Run(sim.run_id, streams[TELEMETRY_STREAM], streams[MODBUS_STREAM], sim.attacks)


def to_json(event) -> str:
    return json.dumps(event.model_dump(mode="json", by_alias=True), separators=(",", ":"))


def play(sim: Simulation, out: Optional[Path] = None, client=None, speed: float = 0.0) -> Counter:
    """Run sim to its end and send each event out when it arrives. Returns event counts per stream.

    out: directory for one JSON Lines file per stream, plus attacks.jsonl if there are attacks.
    client: Redis client; each stream entry has the fields run_id and event (the JSON payload).
    speed: simulated seconds per wall second; 0 or less means no waiting.

    The labels are complete from the start, because the plan is fixed. After an
    interrupted run, some of them can lie later than the last event.
    """
    counts, files = Counter(), {}
    wall_start = time.monotonic()

    def wait_until(seconds: float) -> None:
        if speed > 0:
            time.sleep(max(0.0, seconds / speed - (time.monotonic() - wall_start)))

    if out:
        out.mkdir(parents=True, exist_ok=True)
        labels = out / "attacks.jsonl"
        labels.unlink(missing_ok=True)
        if sim.attacks:
            labels.write_text("".join(to_json(record) + "\n" for record in sim.attacks), encoding="utf-8", newline="\n")
        files = {stream: open(out / name, "w", encoding="utf-8", newline="\n") for stream, name in FILES.items()}
    try:
        while not sim.done:
            wait_until(sim.t)
            for arrival, stream, event in sim.step():
                payload = to_json(event)
                if files:
                    files[stream].write(payload + "\n")
                if client:
                    wait_until((arrival - sim.cfg.start).total_seconds())
                    client.xadd(stream, {"run_id": sim.run_id, "event": payload})
                counts[stream] += 1
    finally:
        for f in files.values():
            f.close()
    return counts
