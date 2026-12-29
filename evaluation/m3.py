"""How well M3 names windows and alarms, next to simple rules (Milestone 2, sections 6.1 and 6.3).

Probabilities have one row per row of a snapshot and the columns CLASSES.
"""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
from math import ceil
from typing import Iterable

import numpy as np

from common.schemas import AttackType
from etl.snapshots import NORMAL, Snapshot, attack_free
from evaluation.baselines import CLASSES, SETPOINT, static_rules
from evaluation.metrics import alarm_columns, group_alarms
from features.windows import WINDOW
from models.m3 import since_change

SPOOFING = AttackType.SENSOR_SPOOFING.value
MOMENTS = {"first_window": 0, "2_windows_later": 2, "end": None}  # windows after the first one, None for all
LATE = 30  # windows after the setpoint change (15 minutes). The attacks of train put the setpoint back before


def rules(train: Snapshot, snapshot: Snapshot, m2_flags: np.ndarray) -> np.ndarray:
    """The class of every row by simple rules. m2_flags: the rows of the snapshot that count as an alarm of M2."""
    def writes(s: Snapshot) -> np.ndarray:
        return s.column("writes_single") + s.column("writes_multiple")

    free = attack_free(train)
    return np.select(
        [writes(snapshot) > writes(train)[free].max(),
         snapshot.column("registers") > train.column("registers")[free].max(),
         static_rules(snapshot)[SETPOINT], m2_flags],
        [AttackType.COMMAND_FLOOD.value, AttackType.RECONNAISSANCE.value, AttackType.MALICIOUS_SETPOINT.value,
         SPOOFING], NORMAL)


def longest_hold(train: Snapshot) -> int:
    """The longest time for which a spoofing attack of train held its setpoint, rounded up to whole windows."""
    return ceil(max(a.parameters["restored_after_s"] for a in train.attacks if a.attack_type.value == SPOOFING)
                / WINDOW.total_seconds())


def changed_recently(train: Snapshot, snapshot: Snapshot) -> np.ndarray:
    """One flag per row: a setpoint of the PLC changed at most longest_hold(train) windows ago."""
    return since_change(snapshot.table) <= longest_hold(train)


def most_frequent_attack(classes: np.ndarray) -> str:
    """The most frequent attack class, or normal if there is none."""
    attacks = Counter(name for name in classes.tolist() if name != NORMAL)
    return attacks.most_common(1)[0][0] if attacks else NORMAL


def per_alarm(snapshot: Snapshot, flags: np.ndarray, probabilities: np.ndarray, by_rule: np.ndarray) -> list[dict]:
    """The classes that M3 and the rules give to each alarm at each of MOMENTS, from its flagged windows so far.

    M3 takes the window with the lowest probability of normal. by_rule: the class of every row by the rules. They give
    an alarm the most frequent attack class of its windows. The true class is the most frequent attack type of all its
    flagged windows, or normal for a false alarm.
    """
    run, plc, start, _ = alarm_columns(snapshot)
    (flagged, alarm), labels, results = group_alarms(run, plc, start, flags), snapshot.column("label"), []
    for number in np.unique(alarm):
        rows, moments = flagged[alarm == number], {}
        for moment, windows in MOMENTS.items():
            so_far = rows if windows is None else rows[start[rows] - start[rows[0]] <= windows * np.timedelta64(WINDOW)]
            least_normal = so_far[probabilities[so_far, 0].argmin()]
            moments[moment] = {"m3": CLASSES[probabilities[least_normal].argmax()],
                               "rules": most_frequent_attack(by_rule[so_far])}
        results.append({"run_id": run[rows[0]], "plc_id": plc[rows[0]], "start": f"{start[rows[0]]}",
                        "true_class": most_frequent_attack(labels[rows]), "moments": moments})
    return results


def missed_spoofing(snapshot: Snapshot, predicted: np.ndarray) -> dict[str, dict]:
    """Per PLC with spoofing attacks: how many windows they have, and how many of these M3 calls something else.

    all: every window. late: those LATE windows or more after the window of the setpoint change, if they end before the
    attack puts the setpoint back.
    """
    ids, starts, results = snapshot.column("attack_id"), snapshot.column("window_start"), {}
    for a in snapshot.attacks:
        if a.attack_type.value == SPOOFING:
            mine = ids == a.attack_id
            back = np.datetime64(a.start_ts.replace(tzinfo=None) + timedelta(seconds=a.parameters["restored_after_s"]))
            late = (starts >= starts[mine].min() + LATE * np.timedelta64(WINDOW)) & (
                starts + np.timedelta64(WINDOW) <= back)
            counts = results.setdefault(a.target_plc, {part: {"windows": 0, "missed": 0} for part in ("all", "late")})
            for part, rows in (("all", mine), ("late", mine & late)):
                counts[part]["windows"] += int(rows.sum())
                counts[part]["missed"] += int((rows & (predicted != SPOOFING)).sum())
    return results


def reliability(probability: np.ndarray, is_attack: np.ndarray, borders: Iterable[float]) -> list[dict]:
    """Groups by the probability of an attack: its mean next to the real share of attacks. A border belongs to the
    group above it.
    """
    edges = (0, *borders, 1)
    group, results = np.digitize(probability, edges[1:-1]), []
    for i, (low, high) in enumerate(zip(edges, edges[1:])):
        mine = group == i
        results.append({"from": low, "to": high, "number": int(mine.sum()), **({
            "mean_probability": float(probability[mine].mean()), "share_of_attacks": float(is_attack[mine].mean())
        } if mine.any() else {"mean_probability": None, "share_of_attacks": None})})
    return results
