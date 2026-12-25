"""Features of 30 s windows, one row per PLC (Milestone 2, sections 3.3 and 3.5).

Online ingestion and the offline ETL both use this module, and no other code
defines a feature. It works on typed events and knows nothing about Redis or
the database.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from statistics import fmean
from typing import Iterable, NamedTuple, Union

from common.reference import WEEKDAYS, Reference
from common.registers import BY_ADDRESS, BY_NAME, REGISTERS
from common.schemas import PLC_FOR_STAGE, STAGE_FIELDS, FunctionCode, ModbusEvent, ModbusStatus, TelemetryEvent

FEATURE_VERSION = 1  # raise it when a feature is added, removed or changes its meaning
WINDOW = timedelta(seconds=30)
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
MAX_WRITE_GAP_S = 3600.0  # longer gaps count as this one, and so does having no gap to measure

Event = Union[TelemetryEvent, ModbusEvent]


class Row(NamedTuple):
    start: datetime
    plc_id: str
    features: dict  # name -> number or None


def window_start(ts: datetime) -> datetime:
    """Start of the window [start, start + 30 s) that holds ts."""
    return ts - (ts - EPOCH) % WINDOW


def event_key(event: Event) -> tuple:
    """Identity within a run. Events with the same key are copies of one event."""
    return (event.stage.value, event.seq) if isinstance(event, TelemetryEvent) else (event.txn_id,)


class FeatureBuilder:
    """Builds the rows of one run, one window after the other.

    Between windows it carries the setpoints in force, the latest readings, the
    source/register pairs seen so far, the time of the last write and safe mode.
    A carried value is only replaced by a newer event, so update() gives the
    same state for every order of the same events.
    """

    def __init__(self, reference: Reference):
        self.inventory = {asset.ip for asset in reference.assets}
        self.maintenance = reference.maintenance
        self.setpoints = {r.name: ((EPOCH, ""), r.default) for r in REGISTERS}  # name -> ((ts, txn_id), value)
        self.latest: dict = {}  # stage -> newest TelemetryEvent
        self.last_write: dict = {}  # PLC -> ts
        self.seen: set = set()  # (src_ip, PLC, register address)
        self.safe_mode: set = set()  # PLCs
        self._safe_mode_changes: list = []  # (ts, PLC, on) of windows that are not built yet

    def update(self, event: Event) -> None:
        """Carry an event into the state for the windows after it."""
        if isinstance(event, TelemetryEvent):
            latest = self.latest.get(event.stage)
            if latest is None or (event.ts, event.seq) > (latest.ts, latest.seq):
                self.latest[event.stage] = event
            return
        plc, address = event.dst_plc, event.register_address
        self.seen.add((event.src_ip, plc, address))
        if event.is_write:
            self.last_write[plc] = max(event.ts, self.last_write.get(plc, EPOCH))
            if event.status is ModbusStatus.OK and (plc, address) in BY_ADDRESS:
                self._set(BY_ADDRESS[plc, address].name, (event.ts, event.txn_id), event.value)

    def _set(self, name: str, key: tuple, value: int) -> None:
        if key > self.setpoints[name][0]:
            self.setpoints[name] = (key, value)

    def set_safe_mode(self, plc: str, ts: datetime, on: bool) -> None:
        """The PLC enters or leaves safe mode at ts. Call it in time order, before the window of ts is built.

        Entering puts the setpoints at the register defaults, without any
        Modbus write. Leaving only clears the flag.
        """
        self._safe_mode_changes.append((ts, plc, on))

    def _apply_safe_mode(self, end: datetime) -> None:
        while self._safe_mode_changes and self._safe_mode_changes[0][0] < end:
            ts, plc, on = self._safe_mode_changes.pop(0)
            (self.safe_mode.add if on else self.safe_mode.discard)(plc)
            for register in REGISTERS:
                if on and register.plc == plc:  # "\x7f" sorts after every txn_id, so safe mode wins a tie
                    self._set(register.name, (ts, "\x7f"), register.default)

    def window(self, start: datetime, events: Iterable[Event]) -> list[Row]:
        """Rows of the window that starts at start, from all its events in any order.

        Windows must come in time order, without gaps.
        """
        events, end = list(events), start + WINDOW
        planned = self._planned_changes(start, end)
        commands = {
            plc: self._commands(plc, [e for e in events if isinstance(e, ModbusEvent) and e.dst_plc == plc], planned)
            for plc in PLC_FOR_STAGE.values()
        }  # before the update, because they compare with earlier windows
        for event in events:
            self.update(event)
        self._apply_safe_mode(end)
        return [
            Row(start, plc, {
                **commands[plc],
                **{f"sp_{r.name}": self.setpoints[r.name][1] for r in REGISTERS if r.plc == plc},
                "safe_mode": int(plc in self.safe_mode),
                "safe_mode_any": int(bool(self.safe_mode)),  # safe mode on one PLC also cuts the flow at the others
                **self._readings(stage, [e for e in events if isinstance(e, TelemetryEvent) and e.stage is stage], end),
            })
            for stage, plc in PLC_FOR_STAGE.items()
        ]

    def _planned_changes(self, start: datetime, end: datetime) -> list[tuple]:
        """(start, end, register, value) of each planned change whose maintenance window overlaps this one.

        Midnight is a window border, so a window lies within one day.
        """
        day = start.date()
        changes = [
            (datetime.combine(day, w.start, timezone.utc), datetime.combine(day, w.end, timezone.utc),
             BY_NAME[change.setpoint], change.value)
            for w in self.maintenance if WEEKDAYS[day.weekday()] in w.weekdays for change in w.changes
        ]
        return [c for c in changes if c[0] < end and start < c[1]]

    def _commands(self, plc: str, commands: list[ModbusEvent], planned: list[tuple]) -> dict:
        planned = [c for c in planned if c[2].plc == plc]
        writes = [e for e in commands if e.is_write]
        times = sorted(e.ts for e in writes)
        if plc in self.last_write:
            times.insert(0, self.last_write[plc])  # before this window, so first
        codes = [e.function_code for e in commands]
        return {
            "reads": codes.count(FunctionCode.READ_HOLDING_REGISTERS),
            "writes_single": codes.count(FunctionCode.WRITE_SINGLE_REGISTER),
            "writes_multiple": codes.count(FunctionCode.WRITE_MULTIPLE_REGISTERS),
            "exceptions": sum(e.status is ModbusStatus.EXCEPTION for e in commands),
            "sources": len({e.src_ip for e in commands}),
            "unknown_source_commands": sum(e.src_ip not in self.inventory for e in commands),
            "registers": len({e.register_address for e in commands}),
            "new_source_registers": len({(e.src_ip, plc, e.register_address) for e in commands} - self.seen),
            "write_gap_min_s": min([MAX_WRITE_GAP_S, *((b - a).total_seconds() for a, b in zip(times, times[1:]))]),
            "unplanned_writes": sum(
                not any(begin <= e.ts < end and e.register_address == register.address and e.value == value
                        for begin, end, register, value in planned)
                for e in writes),
            "in_maintenance": int(bool(planned)),
        }

    def _readings(self, stage, readings: list[TelemetryEvent], end: datetime) -> dict:
        latest = self.latest.get(stage)
        features = {"readings": len(readings)}
        for name in (*sorted(STAGE_FIELDS[stage]), "pump_on"):
            values = [getattr(e, name) for e in readings]
            features[f"{name}_last"] = getattr(latest, name) + 0 if latest else None  # + 0: a bool becomes a number
            features[f"{name}_mean"] = fmean(values) if values else None  # fmean gives the same result in any order
        features["telemetry_age_s"] = (end - latest.ts).total_seconds() if latest else None
        return features


def build_rows(reference: Reference, events: Iterable[Event],
               safe_mode: Iterable[tuple[str, datetime, bool]] = ()) -> list[Row]:
    """All rows of a finished run, from the window of its first event to the window of its last one.

    events: telemetry and Modbus events in any order; copies count once.
    safe_mode: the arguments of set_safe_mode() for each change, in time order.
    """
    builder = FeatureBuilder(reference)
    for change in safe_mode:
        builder.set_safe_mode(*change)
    windows: dict[datetime, list[Event]] = {}
    for event in {event_key(e): e for e in events}.values():
        windows.setdefault(window_start(event.ts), []).append(event)
    rows = []
    if windows:
        start, last = min(windows), max(windows)
        while start <= last:
            rows += builder.window(start, windows.get(start, ()))
            start += WINDOW
    return rows
