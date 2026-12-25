"""From the two Redis streams to the database (Milestone 2, sections 3.3 to 3.5).

Every batch is one database transaction, and its entries are acknowledged only
after the commit. The entries of an open window stay unacknowledged until the
window is stored. So a restart reads them again, finds the run and finishes it.
"""

from __future__ import annotations

import time
from collections import Counter, deque
from datetime import datetime, timedelta
from typing import NamedTuple, Optional, Union

import redis

from common.reference import Reference
from common.schemas import MODBUS_STREAM, TELEMETRY_STREAM
from features.windows import EPOCH, Event, event_key
from ingestion.validator import MAX_RUN_ID, clean, payload, validate
from ingestion.windows import RunWindows

STREAMS = (TELEMETRY_STREAM, MODBUS_STREAM)
GROUP = CONSUMER = "ingestion"
READ_COUNT = 500  # entries per stream and read
IDLE_BLOCK_MS = 1000
MAX_MS = 250_000_000_000_000  # year 9892; an id can be set by hand to any number


class Entry(NamedTuple):
    stream: str
    id: bytes
    fields: dict[bytes, bytes]
    result: Union[Event, str]  # or the reason for quarantine
    again: bool  # was read before the last stop, but not acknowledged

    @property
    def run_id(self) -> str:
        return clean(self.fields.get(b"run_id", b""), MAX_RUN_ID)

    @property
    def ms(self) -> int:
        """When it reached Redis."""
        return int(self.id.split(b"-")[0])

    @property
    def received_at(self) -> datetime:
        """The Redis time, with the last digits of the id's sequence number as microseconds."""
        return EPOCH + timedelta(milliseconds=min(self.ms, MAX_MS), microseconds=int(self.id.split(b"-")[1]) % 1000)

    @property
    def rejected(self) -> tuple:
        """Its quarantine row without the reason. This finds the row again if a stop came before the acknowledgement."""
        return self.stream, payload(self.fields), self.run_id or None, self.received_at

    @property
    def order(self) -> tuple:
        # Ids of two streams only compare to the millisecond. Within one, the event time decides.
        return self.ms, EPOCH if isinstance(self.result, str) else self.result.ts, self.stream


class Reader:
    """Both streams as one sequence, in the order of their Redis ids.

    XREADGROUP returns the streams separately, and in a backlog one can be far
    ahead of the other. So each stream has a buffer. An entry may only leave
    while the other buffer has a later one, or once a read of the other stream
    that started after this entry arrived returned nothing.
    """

    def __init__(self, client, count: int = READ_COUNT):
        self.client, self.count = client, count
        self.buffers = {stream: deque() for stream in STREAMS}
        self.cursors = dict.fromkeys(STREAMS, "0")  # first the unacknowledged entries, then ">" for new ones
        for stream in STREAMS:
            try:
                client.xgroup_create(stream, GROUP, id="0", mkstream=True)
            except redis.ResponseError as exc:
                if "BUSYGROUP" not in str(exc):  # the group exists already
                    raise

    def next_batch(self, block_ms: Optional[int] = None) -> list[Entry]:
        """The next entries, or [] if both streams have nothing new within block_ms (None: do not wait)."""
        while empty := [stream for stream in STREAMS if not self.buffers[stream]]:
            both = len(empty) == len(STREAMS)
            if not both:
                time.sleep(0.002)  # later than the ms of every id in the other buffer, so no smaller id can follow
            if not self._read(empty, block_ms if both else None):
                break
        batch, buffers = [], self.buffers.values()
        while all(buffers) or (empty and any(buffers)):
            batch.append(min(filter(None, buffers), key=lambda buffer: buffer[0].order).popleft())
        return batch

    def _read(self, streams: list[str], block_ms: Optional[int]) -> bool:
        """Read into the buffers. False if there was nothing new."""
        reply = self.client.xreadgroup(
            GROUP, CONSUMER, {stream: self.cursors[stream] for stream in streams}, count=self.count, block=block_ms)
        for name, entries in reply:
            stream = name.decode()
            again = self.cursors[stream] != ">"
            if again:
                self.cursors[stream] = entries[-1][0] if entries else ">"
            for id_, fields in entries:
                if fields:
                    self.buffers[stream].append(Entry(stream, id_, fields, validate(stream, fields), again))
                else:  # deleted from the stream while it was pending
                    self.client.xack(stream, GROUP, id_)
        return bool(reply)


class Pipeline:
    def __init__(self, client, database, reference: Reference, count: int = READ_COUNT):
        self.client, self.database, self.reference = client, database, reference
        self.reader = Reader(client, count)
        self.runs: dict[str, RunWindows] = {}
        self.unacknowledged: dict[tuple, tuple] = {}  # (stream, id) -> (run, event time)
        self.totals = {stream: Counter() for stream in STREAMS}
        self.window_rows = 0
        self.max_lag_s = 0.0  # from the arrival in Redis to the commit
        self.stopping = False  # set it to stop after the current batch

    def run(self, drain: bool = False) -> None:
        """Process entries until stopping is set, or with drain until the streams are empty; then close all windows."""
        while not self.stopping:
            batch = self.reader.next_batch(None if drain else IDLE_BLOCK_MS)
            if batch:
                self.process(batch)
            elif drain:
                return self.process([], finish=True)
            else:
                self.database.check()  # without its lock, another process may have taken over

    def process(self, batch: list[Entry], finish: bool = False) -> None:
        handled = self.database.quarantined([entry.received_at for entry in batch if entry.again])
        known = {}  # key -> event, of the stored events and of this batch
        for stream in STREAMS:
            known |= self.database.known(stream, [
                (entry.run_id, *event_key(entry.result))
                for entry in batch if entry.stream == stream and not isinstance(entry.result, str)])

        events, quarantine, rows, done = [], [], [], []
        counts = {stream: Counter() for stream in STREAMS}
        for entry in batch:
            stream, run_id, event, reason = entry.stream, entry.run_id, entry.result, None
            if entry.again and entry.rejected in handled:
                done.append((stream, entry.id))
                continue
            counts[stream]["received"] += 1
            if isinstance(event, str):
                reason = event
            else:
                if run_id not in self.runs:
                    self.runs[run_id] = self.database.load_run(run_id, self.reference)
                run, key = self.runs[run_id], (run_id, *event_key(event))
                if key not in known:
                    reason = run.clock_error(event)
                    if not reason:
                        known[key] = event
                        events.append((stream, run_id, event, run.add(event)))
                        rows += [(run_id, row) for row in run.close()]
                elif event != known[key]:
                    name = "seq" if stream == TELEMETRY_STREAM else "txn_id"
                    reason = f"{name}: already used by an event with other content"
                if not reason:
                    self.unacknowledged[stream, entry.id] = run, event.ts
            if reason:
                quarantine.append((*entry.rejected, reason))
                counts[stream]["quarantined"] += 1
                done.append((stream, entry.id))
        if finish:
            rows += [(run_id, row) for run_id, run in self.runs.items() for row in run.close(everything=True)]

        new, written = self.database.store(events, quarantine, rows)

        done += [key for key, (run, ts) in self.unacknowledged.items() if ts < run.closed_until]
        for stream in STREAMS:
            if ids := [id_ for name, id_ in done if name == stream]:
                self.client.xack(stream, GROUP, *ids)
            self.totals[stream] += counts[stream]
            self.totals[stream]["stored"] += new.get((stream, False), 0) + new.get((stream, True), 0)
            self.totals[stream]["late"] += new.get((stream, True), 0)
        for key in done:
            self.unacknowledged.pop(key, None)
        self.window_rows += written
        if batch:
            self.max_lag_s = max(self.max_lag_s, time.time() - batch[0].ms / 1000)
