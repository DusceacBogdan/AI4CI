"""Window builder: decides by event time which window an event belongs to and when a window closes.

A run is only measured against its own events and never against the wall clock,
because simulated runs can be 1x or thousands of times faster than real time.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

from common.reference import Reference
from features.windows import EPOCH, WINDOW, Event, FeatureBuilder, Row, window_start

LATENESS = timedelta(seconds=5)  # a window closes at the first event this long after its end
MAX_OFFSET = timedelta(minutes=5)  # further away from the newest event of its run, a timestamp counts as wrong


class RunWindows:
    """The open windows of one run. It expects every event once, without copies."""

    def __init__(self, reference: Reference):
        self.builder = FeatureBuilder(reference)
        self.open: list[Event] = []  # the events of every window that is not closed
        self.latest: Optional[datetime] = None  # newest event time
        self.closed_until = EPOCH  # events before this moment are late
        self.started = False  # True once a window was built; from then on no window is left out

    def resume(self, latest: datetime, last_end: Optional[datetime]) -> None:
        """Continue a stored run. last_end: end of its last stored window. Its events must follow, with put()."""
        self.latest, self.started = latest, last_end is not None
        self.closed_until = max(window_start(latest - LATENESS), last_end or EPOCH)

    def put(self, event: Event) -> bool:
        """Put an event where it belongs. True if its window is closed, so that only the state gets it."""
        late = event.ts < self.closed_until
        if late:
            self.builder.update(event)
        else:
            self.open.append(event)
        return late

    def clock_error(self, event: Event) -> Optional[str]:
        """Why this event time cannot be right, or None.

        One time far ahead would make every real event after it late. Times far
        behind would each create a new chunk in the database.
        """
        # ponytail: the first event of a run is trusted. If its time is wrong, or after a real gap of more than
        # 5 minutes, the rest of the run ends in quarantine. Real plant data would need the wall clock too.
        if self.latest and abs(event.ts - self.latest) > MAX_OFFSET:
            side = "ahead of" if event.ts > self.latest else "behind"
            return f"ts: more than {MAX_OFFSET.seconds // 60} minutes {side} the newest event of the run"
        return None

    def add(self, event: Event) -> bool:
        """A new event of the run. True if it is late."""
        self.latest = max(event.ts, self.latest or event.ts)
        return self.put(event)

    def close(self, everything: bool = False) -> list[Row]:
        """Rows of the windows that are complete now, or of all windows up to the newest event."""
        until = window_start(self.latest) + WINDOW if everything else window_start(self.latest - LATENESS)
        if until <= self.closed_until:
            return []
        start = self.closed_until if self.started else window_start(min(e.ts for e in self.open))
        rows = []
        while start < until:
            end = start + WINDOW
            rows += self.builder.window(start, [e for e in self.open if e.ts < end])
            self.open = [e for e in self.open if e.ts >= end]
            start, self.started = end, True
        self.closed_until = until
        return rows
