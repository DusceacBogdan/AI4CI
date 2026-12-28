"""Detection metrics per attack event (Milestone 2, section 6.3).

They count attacks and alarms, never single windows, and use no point
adjustment. Every detector is measured with the same function: the static
rules, M1 and later the trigger.

An alarm is a group of flagged windows of one run and PLC, with at most 10
unflagged windows (5 minutes) between two flagged ones. It is false if none
of its flagged windows belongs to an attack. So an alarm that starts up to 5
minutes before an attack counts as true if the attack is flagged too. An
attack is detected if at least one of its windows is flagged.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import median

import numpy as np

from common.schemas import PLC_IDS
from etl.snapshots import NORMAL, Snapshot, attack_free
from features.windows import WINDOW

MAX_UNFLAGGED = 10  # windows between two flagged windows of one alarm


def simulated_days(snapshot: Snapshot) -> float:
    return snapshot.table.num_rows / len(PLC_IDS) * WINDOW.total_seconds() / 86400


def alarm_columns(snapshot: Snapshot) -> tuple[np.ndarray, ...]:
    """(run, PLC, window start, whether it belongs to an attack) of every row, for count_alarms()."""
    return (*(snapshot.column(name) for name in ("run_id", "plc_id", "window_start")),
            snapshot.column("label") != NORMAL)


def group_alarms(run: np.ndarray, plc: np.ndarray, start: np.ndarray, flags: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
    """(index of every flagged row, number of the alarm it belongs to). The rows must be sorted by run, PLC and time."""
    flagged = np.flatnonzero(flags)
    run, plc, start = (column[flagged] for column in (run, plc, start))
    new = ((run[1:] != run[:-1]) | (plc[1:] != plc[:-1])
           | (start[1:] - start[:-1] > (MAX_UNFLAGGED + 1) * np.timedelta64(WINDOW)))
    return flagged, np.concatenate([[0], np.cumsum(new)])[:len(flagged)]


def count_alarms(run: np.ndarray, plc: np.ndarray, start: np.ndarray, in_attack: np.ndarray,
                 flags: np.ndarray) -> tuple[int, int]:
    """(alarms, false alarms), from one value per row. The rows must be sorted by run, PLC and time."""
    flagged, alarm = group_alarms(run, plc, start, flags)
    if not len(flagged):
        return 0, 0
    alarms = int(alarm[-1]) + 1
    return alarms, alarms - len(set(alarm[in_attack[flagged]]))


def longest_false_alarm_min(snapshot: Snapshot, flags: np.ndarray) -> float:
    """Minutes from the start of the first to the end of the last flagged window. 0 without a false alarm."""
    run, plc, start, in_attack = alarm_columns(snapshot)
    flagged, alarm = group_alarms(run, plc, start, flags)
    false = ~np.isin(alarm, alarm[in_attack[flagged]])
    start, alarm = start[flagged][false], alarm[false]
    lengths = [np.ptp(start[alarm == number]) + np.timedelta64(WINDOW) for number in np.unique(alarm)]
    return float(max(lengths) / np.timedelta64(1, "m")) if lengths else 0.0


def detection_metrics(snapshot: Snapshot, flags: np.ndarray) -> dict:
    """The metrics of a detector that gave one flag per row of the snapshot. A ratio of nothing is None."""
    flags = np.asarray(flags, bool)
    if flags.shape != (snapshot.table.num_rows,):
        raise ValueError("there must be one flag per row")
    ids, starts = snapshot.column("attack_id"), snapshot.column("window_start")
    first = {}  # attack id -> start of its first flagged window
    for i in np.flatnonzero(flags):
        if ids[i] is not None:
            first.setdefault(ids[i], starts[i])
    total, delays = defaultdict(int), defaultdict(list)
    for a in snapshot.attacks:
        total[a.attack_type.value] += 1
        if a.attack_id in first:
            end = first[a.attack_id] + np.timedelta64(WINDOW)
            delays[a.attack_type.value].append(float((end - np.datetime64(a.start_ts.replace(tzinfo=None)))
                                                     / np.timedelta64(1, "s")))
    detected = sum(map(len, delays.values()))
    alarms, false = count_alarms(*alarm_columns(snapshot), flags)
    free = attack_free(snapshot)
    return {
        "attacks": len(snapshot.attacks),
        "detected": detected,
        "event_recall": detected / len(snapshot.attacks) if snapshot.attacks else None,
        "alarms": alarms,
        "false_alarms": false,
        "alarm_precision": (alarms - false) / alarms if alarms else None,
        "false_alarms_per_day": false / simulated_days(snapshot),
        "flagged_share_of_attack_free_rows": float(flags[free].mean()) if free.any() else None,
        "per_type": {
            kind: {"attacks": total[kind], "detected": len(delays[kind]),
                   "median_time_to_detect_s": median(delays[kind]) if delays[kind] else None}
            for kind in sorted(total)
        },
    }
