"""Publish recorded events again to both Redis streams, under a new run id (Milestone 2, section 3.3).

The events come from the files of the simulator or from the database. They go
out in event-time order, each one once. Arrival times are not stored, so the
replay has no late events and no copies.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

from common.schemas import MODBUS_STREAM, TELEMETRY_STREAM, TelemetryEvent
from etl.snapshots import read_json_lines
from features.windows import Event, event_key
from ingestion.validator import MODELS
from simulator.run import FILES, to_json

MAX_PIPELINE = 1000  # entries sent to Redis at once


def read_files(folder: Path) -> list[Event]:
    """The events of telemetry.jsonl and modbus.jsonl. Raises OSError, and ValueError for a line that is no event."""
    return [event for stream, name in FILES.items() for event in read_json_lines(folder / name, MODELS[stream])]


def replay(events: Iterable[Event], client, run_id: str, speed: float) -> dict[str, int]:
    """Publish the events with their original timestamps. Returns how many went to each stream.

    speed: simulated seconds per wall second; 0 or less means no waiting.
    """
    events = sorted({event_key(e): e for e in events}.values(), key=lambda e: e.ts)
    counts = dict.fromkeys(FILES, 0)
    wall_start = time.monotonic()
    pipe = client.pipeline(transaction=False)
    for event in events:
        if speed > 0:
            wait = (event.ts - events[0].ts).total_seconds() / speed - (time.monotonic() - wall_start)
            if wait > 0:
                pipe.execute()
                time.sleep(wait)
        stream = TELEMETRY_STREAM if isinstance(event, TelemetryEvent) else MODBUS_STREAM
        pipe.xadd(stream, {"run_id": run_id, "event": to_json(event)})
        counts[stream] += 1
        if len(pipe) >= MAX_PIPELINE:
            pipe.execute()
    pipe.execute()
    return counts
