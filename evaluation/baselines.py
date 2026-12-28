"""Baselines for the detection models (Milestone 2, section 6.1): python -m evaluation.baselines

Static rules for the trigger and M1, persistence for M2, majority class for M3.
Reads the snapshots of python -m etl split and writes docs/results/baselines/.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from common.registers import REGISTERS
from common.schemas import PLC_FOR_STAGE, STAGE_FIELDS, AttackType
from etl.snapshots import MANIFEST, NORMAL, Snapshot, attack_free, load_snapshot
from etl.splits import CONFIG
from evaluation.metrics import detection_metrics
from features.windows import WINDOW
from simulator.config import load_config

SNAPSHOTS, OUT = Path("data/snapshots"), Path("docs/results/baselines")
SNAPSHOT_NAMES = ("train", "validation", "validation_known_source")
SOURCE = ("seeds", "rows", "rows_per_label", "feature_version", "git_commit", "git_dirty")  # of a manifest
CLASSES = (NORMAL, *(kind.value for kind in AttackType))
HORIZONS = (1, 2, 10)  # windows
PLAN_RULES = "Plan: outside the safe band or write from an unknown address"
ANY_COMMAND = "Any command from an unknown address"
SETPOINT = "Setpoint in force outside the operator range"


def load_snapshots(folder: Path, names: Iterable[str] = SNAPSHOT_NAMES) -> dict[str, Snapshot]:
    """The snapshots of these splits. Raises ValueError if one of them is missing, damaged or of something else."""
    try:
        snapshots = {name: load_snapshot(folder / name) for name in names}
        for name, snapshot in snapshots.items():
            if snapshot.manifest.get("split") != name:  # e.g. a stored run with this id
                raise ValueError(f"{folder / name} is not the snapshot of the split {name}")
            if missing := {*SOURCE, "run_ids"} - set(snapshot.manifest):  # a stored run has no seeds, so not earlier
                raise ValueError(f"{folder / name / MANIFEST} lacks {', '.join(sorted(missing))}")
    except ValueError as exc:
        raise ValueError(f"{exc}. Build the snapshots with python -m etl split {' '.join(names)}") from None
    return snapshots


def static_rules(snapshot: Snapshot) -> dict[str, np.ndarray]:
    """One flag per row for each rule. There is no feature for the source of a write, so the rule for unknown
    writes flags a window that has a write and a command from an unknown address."""
    plc = snapshot.column("plc_id")
    outside = np.zeros(len(plc), bool)
    for stage, bands in load_config(CONFIG).safe_bands.items():
        for name, (low, high) in bands.items():
            value = snapshot.column(f"{name}_last")  # NaN before the first reading, and NaN is not outside
            outside |= (plc == PLC_FOR_STAGE[stage]) & ((value < low) | (value > high))
    unknown = snapshot.column("unknown_source_commands") > 0
    setpoint = np.zeros(len(plc), bool)
    for register in REGISTERS:
        if register.operator_range:
            low, high = register.operator_range
            value = snapshot.column(f"sp_{register.name}")  # NaN in the rows of the other PLCs
            setpoint |= (value < low) | (value > high)
    write = snapshot.column("writes_single") + snapshot.column("writes_multiple") > 0
    return {
        PLAN_RULES: outside | (unknown & write),
        "Outside the safe band only": outside,
        "Write from an unknown address only": unknown & write,
        ANY_COMMAND: unknown,
        SETPOINT: setpoint,
    }


def persistence(snapshot: Snapshot) -> list[dict]:
    """Mean absolute error of the prediction that a sensor keeps its value, per PLC and sensor.

    Only pairs of attack-free rows of one run count, and only if both have readings.
    """
    run, plc, start = (snapshot.column(name) for name in ("run_id", "plc_id", "window_start"))
    free, results = attack_free(snapshot), []
    for stage, plc_id in PLC_FOR_STAGE.items():
        for sensor in sorted(STAGE_FIELDS[stage]):
            value, errors = snapshot.column(f"{sensor}_mean"), {}
            for h in HORIZONS:
                pair = ((run[h:] == run[:-h]) & (plc[:-h] == plc_id) & (plc[h:] == plc_id)
                        & (start[h:] - start[:-h] == h * np.timedelta64(WINDOW)) & free[h:] & free[:-h])
                error = np.abs(value[h:] - value[:-h])[pair]
                errors[h] = float(np.nanmean(error))
            results.append({"plc_id": plc_id, "sensor": sensor, "mae": errors})
    return results


def majority_class(train: Snapshot, validation: Snapshot) -> dict:
    """Always the most frequent label of train, measured on validation."""
    prediction = Counter(train.column("label")).most_common(1)[0][0]
    truth = validation.column("label")
    predicted = np.full(len(truth), prediction)
    return {
        "prediction": prediction, "classes": CLASSES,
        "macro_f1": float(f1_score(truth, predicted, labels=CLASSES, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=CLASSES).tolist(),
    }


# Tables for the results, also used by training/

def table(header: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (header, ["---"] * len(header), *rows))


def detection_table(results: dict[str, dict]) -> str:
    """One line per detector, from the results of detection_metrics()."""
    kinds = list(next(iter(results.values()))["per_type"])

    def found(result, kind) -> str:
        r = result["per_type"][kind]
        delay = r["median_time_to_detect_s"]
        return f"{r['detected']}/{r['attacks']}" + (f" ({delay:.0f} s)" if delay is not None else "")

    def ratio(value, form) -> str:
        return "none" if value is None else format(value, form)

    return table(
        ["Detector", *(kind.replace("_", " ").capitalize() for kind in kinds), "Event recall", "Alarm precision",
         "False alarms per day", "Attack-free rows flagged"],
        [[name, *(found(r, kind) for kind in kinds), ratio(r["event_recall"], ".2f"),
          ratio(r["alarm_precision"], ".2f"), f"{r['false_alarms_per_day']:.1f}",
          ratio(r["flagged_share_of_attack_free_rows"], ".2%")]
         for name, r in results.items()])


def sources(snapshots: dict[str, Snapshot]) -> dict[str, dict]:
    """Where the snapshots come from, without the long parts of the manifest."""
    return {name: {key: s.manifest[key] for key in SOURCE} for name, s in snapshots.items()}


def source_lines(snapshots: dict[str, Snapshot]) -> str:
    return "\n".join(
        f"- `{name}`: seeds {m['seeds'][0]} to {m['seeds'][-1]}, {m['rows']} rows, built at commit "
        f"`{(m['git_commit'] or 'unknown')[:7]}`{' with uncommitted changes' if m['git_dirty'] else ''}"
        for name, m in sources(snapshots).items())


def write_results(out: Path, summary: dict, text: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(text, encoding="utf-8")


README = """# Baselines

Written by `python -m evaluation.baselines`. All numbers are in [summary.json](summary.json).

{sources}

## Static rules (baseline of the trigger and M1)

Per attack type: attacks detected, and in brackets the median time from the start of the attack to the end of the first flagged window. An alarm is a group of flagged windows with at most 5 minutes between them. It is false if none of its flagged windows belongs to an attack. So an alarm that starts up to 5 minutes before an attack counts as true if the attack is flagged too. [metrics.py](../../../evaluation/metrics.py) has the exact rules. Online, every detection comes 5 s later, because a window closes 5 s after its end.

On `validation`:

{validation}

On `validation_known_source`, where reconnaissance and flood come from the address of the HMI:

{known_source}

- The features hold no count of writes from unknown addresses. The rule flags a window that has a write and a command from an unknown address. So a scan counts as detected when someone else writes to the same PLC in the same window. A rule on the writes themselves would find no scan, because scans only read.
- The rule for the setpoint in force needs the ranges in which operators work. It covers the five registers that have one, not the pump modes. It misses an attack whose write was lost on the way to the log.
- Compare the detectors within one table, not across the two. The attack times are the same in both, but the drawn targets and setpoint values are not.
- Both validation splits have the same normal traffic. So the second one is no independent measurement of the false alarms.
- Safe bands exist per stage. The pressure at the intake (PLC-1) has none.

## Persistence (baseline of M2)

The prediction for the mean of a sensor {horizons} windows ahead is its current value. Mean absolute error on the attack-free rows of `validation`. One window is 30 s.

{persistence}

## Majority class (baseline of M3)

The most frequent label of `train` is `{prediction}`. Predicting it for every row of `validation` gives a macro F1 of **{macro_f1:.3f}** over the five classes. Confusion matrix (rows: true label, columns: prediction):

{confusion}

## Not covered yet

The rule policy and the runs with one stream removed (section 6.1 of the plan) need the decision layer and all three models.
"""


def evaluate(snapshots: dict[str, Snapshot], out: Path) -> dict:
    """All baselines. Writes README.md and summary.json to out."""
    rules = {split: {name: detection_metrics(snapshots[split], flags)
                     for name, flags in static_rules(snapshots[split]).items()} for split in SNAPSHOT_NAMES[1:]}
    errors = persistence(snapshots["validation"])
    majority = majority_class(snapshots["train"], snapshots["validation"])
    summary = {"snapshots": sources(snapshots), "static_rules": rules, "persistence_mae": errors,
               "majority_class": majority}
    write_results(out, summary, README.format(
        sources=source_lines(snapshots), validation=detection_table(rules["validation"]),
        known_source=detection_table(rules["validation_known_source"]),
        horizons=", ".join(map(str, HORIZONS[:-1])) + f" or {HORIZONS[-1]}",
        persistence=table(
            ["PLC", "Sensor", *(f"{h} ahead" for h in HORIZONS)],
            [[r["plc_id"], f"`{r['sensor']}`", *(f"{r['mae'][h]:.4f}" for h in HORIZONS)] for r in errors]),
        prediction=majority["prediction"], macro_f1=majority["macro_f1"],
        confusion=table(["", *CLASSES], [[name, *row] for name, row in zip(CLASSES, majority["confusion_matrix"])])))
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation.baselines", description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    try:
        summary = evaluate(load_snapshots(SNAPSHOTS), OUT)
    except KeyboardInterrupt:
        parser.exit(130, "interrupted\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {' '.join(str(exc).split())}\n")
    for split, rules in summary["static_rules"].items():
        for name, r in rules.items():
            print(f"{split}: {name}: {r['detected']}/{r['attacks']} attacks, "
                  f"{r['false_alarms_per_day']:.1f} false alarms per day")
    print(f"wrote {OUT / 'README.md'} and {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
