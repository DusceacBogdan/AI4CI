"""Thresholds and results of the online trigger (Milestone 2, sections 4.1, 6.1 and 6.3).

python -m evaluation.trigger choose         thresholds on validation -> configs/trigger.yaml, docs/results/trigger/
python -m evaluation.trigger runs RUN_ID ...  stored runs next to the offline calculation -> docs/results/trigger/live/

Both use the champions of the model registry. runs also needs POSTGRES_DB and ETL_DB_PASSWORD of .env.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from math import inf, isfinite
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import psycopg
import pyarrow as pa
import yaml

from common.reference import load_reference
from etl.snapshots import Snapshot, attack_free, git_state, make_table
from etl.splits import CONFIG as PLANT
from etl.stored_runs import compare, read_run
from evaluation.baselines import (
    ANY_COMMAND, SETPOINT, SNAPSHOTS, detection_table, load_snapshots, source_lines, sources, static_rules, table,
    write_results,
)
from evaluation.metrics import alarm_columns, count_alarms, detection_metrics, group_alarms, simulated_days
from features.windows import WINDOW, build_rows
from ingestion.storage import connect
from ingestion.trigger import (
    CONFIG, M1, M2, MOST_WRITES, SETPOINT_RANGE, UNKNOWN_SOURCE, WRITE_COUNT, Thresholds, load_settings,
)
from models import m1, m2
from models.registry import Champions, champions, mlflow_session

LIMIT = 3  # false alarms per simulated day on validation, for all inputs together
CHOSEN_ON, MEASURED = "validation", ("validation", "validation_known_source", "trial")
OUT = Path("docs/results/trigger")
TOLERANCE = 1e-9
TARGET_MS = 100
RULES = (UNKNOWN_SOURCE, SETPOINT_RANGE, WRITE_COUNT)


class Scores(NamedTuple):
    """One value per row of a table."""

    m1: np.ndarray
    m2: np.ndarray  # of the alarm sensor of the PLC. NaN: not known, or no such sensor


def score(models: Champions, rows: pa.Table) -> Scores:
    residuals, plcs = m2.score(models.artifacts["m2"], rows), rows["plc_id"].to_numpy()
    own = np.full(len(plcs), np.nan)
    for sensor in models.artifacts["m2"]["thresholds"]:
        mine = plcs == m2.SENSOR_COLUMNS[sensor][0]
        own[mine] = residuals[mine, m2.SENSORS.index(sensor)]
    return Scores(m1.score(models.artifacts["m1"], rows), own)


def write_counts(snapshot: Snapshot) -> np.ndarray:
    return snapshot.column("writes_single") + snapshot.column("writes_multiple")


def fired(snapshot: Snapshot, scores: Scores, thresholds: Thresholds) -> dict[str, np.ndarray]:
    """Input of the trigger -> one flag per row."""
    rules, plcs = static_rules(snapshot), snapshot.column("plc_id")
    limits = {m2.SENSOR_COLUMNS[sensor][0]: limit for sensor, limit in thresholds.m2.items() if limit is not None}
    return {UNKNOWN_SOURCE: rules[ANY_COMMAND], SETPOINT_RANGE: rules[SETPOINT],
            WRITE_COUNT: write_counts(snapshot) > MOST_WRITES,
            M1: scores.m1 >= (inf if thresholds.m1 is None else thresholds.m1),
            M2: scores.m2 >= np.array([limits.get(plc, inf) for plc in plcs])}


def any_of(flags: dict[str, np.ndarray], *names: str) -> np.ndarray:
    return np.any([flags[name] for name in names], axis=0)


def finite(value: float) -> Optional[float]:
    return float(value) if isfinite(value) else None


def choose(models: Champions, snapshot: Snapshot, scores: Scores) -> tuple[Thresholds, Thresholds]:
    """(common thresholds, those of the model files). M2 keeps its own, and M1 gets what is left of the limit: searching
    down from its highest score, the last one before all inputs together first exceed it.
    """
    own = Thresholds(m1=finite(models.artifacts["m1"]["threshold"]),
                     m2={sensor: finite(value) for sensor, value in models.artifacts["m2"]["thresholds"].items()})
    others = any_of(fired(snapshot, scores, own), *RULES, M2)
    columns, days, common = alarm_columns(snapshot), simulated_days(snapshot), None
    for candidate in np.unique(scores.m1)[::-1]:
        if count_alarms(*columns, others | (scores.m1 >= candidate))[1] / days > LIMIT:
            break
        common = float(candidate)
    return Thresholds(m1=common, m2=own.m2), own


def detectors(snapshot: Snapshot, flags: dict[str, np.ndarray]) -> dict[str, dict]:
    """The metrics of the trigger and of its parts."""
    return {name: detection_metrics(snapshot, value) for name, value in (
        ("Trigger", any_of(flags, *flags)), ("Static rules alone", any_of(flags, *RULES)),
        ("Static rules and M1", any_of(flags, *RULES, M1)), ("Static rules and M2", any_of(flags, *RULES, M2)),
        ("M1 alone", flags[M1]), ("M2 alone", flags[M2]))}


SETTINGS = """# Written by python -m evaluation.trigger choose. Do not edit: the thresholds belong together and to these models.
"""

README = """# Online trigger

On `trial`, on which nothing was chosen, the trigger detects **{trigger[detected]} of {trigger[attacks]}** attacks at **{trigger[false_alarms_per_day]:.1f}** false alarms per simulated day. Its static rules alone detect {rules[detected]} at {rules[false_alarms_per_day]:.1f}. On `validation`, where the thresholds were chosen, it detects {chosen[detected]} of {chosen[attacks]} at {chosen[false_alarms_per_day]:.1f}. The limit there is {limit}.

- **What the models add.** M2 adds spoofing: on `trial`, {spoofing[detected]} of {spoofing[attacks]}, and the rules find {rules_spoofing}. M1 adds scans from a known address: on `validation_known_source`, the trigger finds {scans[detected]} of {scans[attacks]}, and the rules {rules_scans}.
- **What they cost.** All false alarms come from the models. On `trial`, {precision:.0%} of the alarms of the trigger belong to an attack, and {rules_precision:.0%} of those of the rules.
- **The limit holds on `validation` only.** Five days fix the rate roughly. On `trial` it is {trigger[false_alarms_per_day]:.1f} per day{above}.
- **Limits of the rule on writes.** It fires at more than {most_writes} writes to a PLC in a window, because {most_writes} is the most in any attack-free window of `train`. An attack with {most_writes} writes or fewer per window stays below it. The number fits this simulated plant only.
- **What the tables do not show.** M1 can miss a second flood from the same known address, and the rule on writes is there for it. The splits hold no second flood, but the [live path](live/README.md) and the trials in the [brief](../../briefs/online-trigger.md) do.

Written by `python -m evaluation.trigger choose` at commit `{commit}`{dirty}. All numbers are in [summary.json](summary.json). Champions: {versions}. The comparison with the live path is in [live](live/README.md).

{sources}

## Thresholds

| Input | Common threshold | In the model file |
| --- | --- | --- |
{thresholds}

M2 keeps the thresholds of its model file, which come from its own limit of 1 false alarm per day. M1 gets the lowest threshold with which all inputs together stay within {limit} per day on `validation`. The next lower score of M1 gives {next_rate:.1f}. They are in [configs/trigger.yaml](../../../configs/trigger.yaml) and count only for these models.

## Next to the static rules

Per attack type: attacks detected, and in brackets the median time from the start of the attack to the end of the first flagged window. Online, every detection comes 5 s later, because a window closes 5 s after its end. An alarm is what the trigger calls an incident. The [baselines](../baselines/README.md) explain the columns. The static rules here are the three of the trigger: a command from an unknown address, a setpoint in force outside the operator range, and more than {most_writes} writes in a window.

{tables}
"""


def choose_command(models: Champions) -> None:
    snapshots = load_snapshots(SNAPSHOTS, ("train", *MEASURED))
    train, chosen_on = snapshots["train"], snapshots[CHOSEN_ON]
    if (most := write_counts(train)[attack_free(train)].max()) != MOST_WRITES:
        raise ValueError(f"an attack-free window of train has up to {most:g} writes, but MOST_WRITES is {MOST_WRITES}")
    scores = {split: score(models, snapshots[split].table) for split in MEASURED}
    common, own = choose(models, chosen_on, scores[CHOSEN_ON])
    flags = {split: fired(snapshots[split], scores[split], common) for split in MEASURED}
    results = {split: detectors(snapshots[split], flags[split]) for split in MEASURED}
    lower = scores[CHOSEN_ON].m1[scores[CHOSEN_ON].m1 < (inf if common.m1 is None else common.m1)].max()
    next_rate = count_alarms(*alarm_columns(chosen_on), any_of(flags[CHOSEN_ON], *RULES, M2)
                             | (scores[CHOSEN_ON].m1 >= lower))[1] / simulated_days(chosen_on)

    versions, state = {name: models.versions[name] for name in (M1, M2)}, git_state()
    summary = {
        "model_versions": versions, "thresholds": common.model_dump(), "model_thresholds": own.model_dump(),
        "limit": LIMIT, "false_alarms_per_day_at_the_next_lower_m1_score": next_rate, "most_writes": MOST_WRITES,
        **state, "snapshots": sources(snapshots), "results": results}
    trial, known = results["trial"], results["validation_known_source"]
    write_results(OUT, summary, README.format(
        trigger=trial["Trigger"], rules=trial["Static rules alone"], chosen=results[CHOSEN_ON]["Trigger"], limit=LIMIT,
        spoofing=trial["Trigger"]["per_type"]["sensor_spoofing"],
        rules_spoofing=trial["Static rules alone"]["per_type"]["sensor_spoofing"]["detected"],
        scans=known["Trigger"]["per_type"]["reconnaissance"],
        rules_scans=known["Static rules alone"]["per_type"]["reconnaissance"]["detected"],
        precision=trial["Trigger"]["alarm_precision"], rules_precision=trial["Static rules alone"]["alarm_precision"],
        above=", above it" if trial["Trigger"]["false_alarms_per_day"] > LIMIT else "", most_writes=MOST_WRITES,
        commit=(state["git_commit"] or "unknown")[:7], dirty=" with uncommitted changes" if state["git_dirty"] else "",
        versions=", ".join(f"{name.upper()} version {version}" for name, version in versions.items()),
        sources=source_lines(snapshots), next_rate=next_rate,
        thresholds="\n".join(f"| {name} | {show(a)} | {show(b)} |" for name, a, b in (
            ("M1 score", common.m1, own.m1), *((f"M2, {sensor}", common.m2[sensor], own.m2[sensor]) for sensor in own.m2))),
        tables="\n\n".join(f"On `{split}`:\n\n{detection_table(results[split])}" for split in MEASURED)))
    Path(CONFIG).write_text(SETTINGS + yaml.safe_dump({
        "thresholds": common.model_dump(), "chosen_for": versions, "model_thresholds": own.model_dump()},
        sort_keys=False), encoding="utf-8")
    for split in MEASURED:
        for name in ("Trigger", "Static rules alone"):
            r = results[split][name]
            print(f"{split}: {name}: {r['detected']}/{r['attacks']} attacks, "
                  f"{r['false_alarms_per_day']:.1f} false alarms per day")
    print(f"wrote {CONFIG} and {OUT / 'README.md'}")


def show(value: Optional[float]) -> str:
    return "none" if value is None else f"{value:.4f}"


# Stored runs

class Online(NamedTuple):
    """What the trigger wrote about one run."""

    alerts: dict[tuple, tuple]  # (window start, PLC) -> (inputs, M1 score, M2 residual, incident)
    incidents: dict[int, tuple]  # id -> (PLC, start, end or None, status)
    windows: list[tuple]  # (start, problem, latency in ms)


def read_online(run_id: str) -> Online:
    with closing(connect("etl_role", "ETL_DB_PASSWORD")) as conn:
        def select(query: str) -> list[tuple]:
            return conn.execute(query, (run_id,)).fetchall()

        return Online(
            {(start, plc): tuple(rest) for start, plc, *rest in select(
                "SELECT window_start, plc_id, inputs, m1_score, m2_residual, incident_id FROM alerts WHERE run_id = %s")},
            {key: tuple(rest) for key, *rest in select(
                "SELECT incident_id, plc_id, opened_at, closed_at, status FROM incidents WHERE run_id = %s")},
            select("SELECT window_start, problem, latency_ms FROM trigger_windows WHERE run_id = %s ORDER BY 1"))


def offline_alerts(snapshot: Snapshot, scores: Scores, flags: dict[str, np.ndarray]) -> tuple[dict, set]:
    """(alerts as in Online but without the incident, incidents as (PLC, first window, end of the last window))"""
    starts, plcs = snapshot.table["window_start"].to_pylist(), snapshot.column("plc_id")
    flagged, number = group_alarms(*(snapshot.column(name) for name in ("run_id", "plc_id", "window_start")),
                                   any_of(flags, *flags))
    alerts = {(starts[i], plcs[i]): ([name for name in flags if flags[name][i]], float(scores.m1[i]),
                                     finite(scores.m2[i])) for i in flagged}
    groups = [flagged[number == n] for n in np.unique(number)]
    return alerts, {(plcs[rows[0]], starts[rows[0]], starts[rows[-1]] + WINDOW) for rows in groups}


def differences(online: Online, alerts: dict, incidents: set) -> list[str]:
    """What is not the same, one line each."""
    def same(a, b) -> bool:
        return a is b is None or (None not in (a, b) and abs(a - b) <= TOLERANCE)

    lines = [f"alert only {where}: {plc} at {start}" for where, keys in (
        ("online", online.alerts.keys() - alerts.keys()), ("offline", alerts.keys() - online.alerts.keys()))
        for start, plc in sorted(keys)]
    for key in sorted(alerts.keys() & online.alerts.keys()):
        (inputs, a1, a2, _), (names, b1, b2) = online.alerts[key], alerts[key]
        if sorted(inputs) != sorted(names) or not (same(a1, b1) and same(a2, b2)):
            lines.append(f"other inputs or scores: {key[1]} at {key[0]}")
    last = {}  # incident -> start of its last alert
    for (start, _), (*_, incident) in online.alerts.items():
        last[incident] = max(start, last.get(incident, start))
    # An incident that is open at the end of its run has no closed_at.
    stored = {(plc, opened, closed or last[key] + WINDOW) for key, (plc, opened, closed, _) in online.incidents.items()}
    return lines + [f"incident differs: {plc} from {start} to {end}" for plc, start, end in sorted(stored ^ incidents)]


LIVE = """# Live path

{runs} runs went through the whole live path: simulator, Redis, ingestion, `window_features`, trigger with the model server, `alerts` and `incidents`. Lost events and arrival jitter have their default values. {verdict}

Written by `python -m evaluation.trigger runs` at commit `{commit}`{dirty}. All numbers are in [summary.json](summary.json).

The offline side starts from the stored raw events: it computes the features of the whole run again, the rules on addresses and setpoints with the code of the [baselines](../../baselines/README.md), the rule on the number of writes, and the scores with direct calls of the model code. Two scores within {tolerance:g} count as equal.

## Runs

{per_run}

An incident is false if none of its alerts lies in an attack. "Without models" counts the windows for which the model server gave no answer. Offline, the models always answer and an unknown residual counts as quiet, so silence online shows up here as a difference. The runs hold {pump_on} windows with the intake pump on and {pump_off} with the pump off.

## Attacks

The time runs from the start of the attack to the end of the first window with an alert. The window closes 5 s after its end.

{attacks}

## All runs together

{detection}

These runs are short, so their false alarms per day say little. The [rates on whole days](../README.md) count.

## Time per window

From the question for new windows to the last statement before the commit, over {windows} windows: median **{median:.1f} ms**, 99% below {p99:.1f} ms, longest **{longest:.1f} ms**. The plan allows {target} ms.
"""


def runs_command(models: Champions, run_ids: list[str]) -> None:
    settings, reference = load_settings(CONFIG), load_reference(PLANT)
    tables, all_attacks, rows, attack_rows, online_flags, rule_flags = [], [], [], [], [], []
    problems, latencies, summary_runs = [], [], []
    for run_id in run_ids:
        stored, online = read_run(run_id), read_online(run_id)
        if not online.windows:
            raise ValueError(f"the trigger has not checked run {run_id}")
        features = build_rows(reference, stored.events)
        end = features[-1].start + WINDOW
        attacks = [a for a in stored.attacks if a.start_ts < end and a.end_ts >= features[0].start]
        snapshot = Snapshot(make_table(run_id, features, attacks), attacks, {})
        scores = score(models, snapshot.table)
        flags = fired(snapshot, scores, settings.thresholds)
        alerts, incidents = offline_alerts(snapshot, scores, flags)
        different = differences(online, alerts, incidents)
        if len(online.windows) != len(features) // len(m2.PLCS):
            different.append(f"{len(online.windows)} windows checked of {len(features) // len(m2.PLCS)}")
        problems += [f"{run_id}: {line}" for line in different]
        latencies += [ms for *_, ms in online.windows]
        starts, plcs, ids = (snapshot.table[name].to_pylist() for name in ("window_start", "plc_id", "attack_id"))
        attack_of = dict(zip(zip(starts, plcs), ids))
        true = {incident for key, (*_, incident) in online.alerts.items() if attack_of.get(key)}
        online_flags.append(np.array([key in online.alerts for key in zip(starts, plcs)]))
        rule_flags.append(any_of(flags, *RULES))
        for a in attacks:
            first = min((start for (start, plc) in online.alerts if attack_of.get((start, plc)) == a.attack_id), default=None)
            inputs = sorted({name for key, (names, *_) in online.alerts.items() if attack_of.get(key) == a.attack_id
                             for name in names})
            attack_rows.append([a.attack_type.value.replace("_", " "), a.target_plc,
                                f"{(a.end_ts - a.start_ts).total_seconds() / 60:.1f} min",
                                "not detected" if first is None else f"{(first + WINDOW - a.start_ts).total_seconds():.0f} s",
                                ", ".join(f"`{name}`" for name in inputs)])
        silent = sum(problem is not None for _, problem, _ in online.windows)
        rows.append([f"`{run_id}`", ", ".join(a.attack_type.value.replace("_", " ") for a in attacks) or "none",
                     len(online.windows), silent, len(online.alerts), len(online.incidents),
                     len(online.incidents.keys() - true), len(different)])
        summary_runs.append({"run_id": run_id, "attacks": [a.attack_type.value for a in attacks],
                             "windows": len(online.windows), "windows_without_models": silent,
                             "alerts": len(online.alerts), "incidents": len(online.incidents),
                             "false_incidents": len(online.incidents.keys() - true), "differences": different,
                             "online_vs_offline_features": compare(stored.online, features)})
        tables.append(snapshot.table)
        all_attacks += attacks
    together = pa.concat_tables(tables)
    order = np.argsort(together["run_id"].to_numpy(), kind="stable")  # the metrics need the rows sorted by run
    both = Snapshot(together.take(order), all_attacks, {})
    results = {"Trigger, as stored": detection_metrics(both, np.concatenate(online_flags)[order]),
               "Static rules alone": detection_metrics(both, np.concatenate(rule_flags)[order])}
    latency = {"median": float(np.median(latencies)), "p99": float(np.quantile(latencies, 0.99)), "max": max(latencies)}
    pump, state = both.column("pump_on_last")[both.column("plc_id") == "PLC-1"], git_state()
    write_results(OUT / "live", {
        **state, "model_versions": settings.chosen_for, "runs": summary_runs, "results": results,
        "latency_ms": latency}, LIVE.format(
        runs=len(run_ids), verdict="**The stored alerts and incidents equal those of the offline calculation in every run.**"
        if not problems else f"**{len(problems)} differences from the offline calculation**, listed in summary.json.",
        commit=(state["git_commit"] or "unknown")[:7], dirty=" with uncommitted changes" if state["git_dirty"] else "",
        tolerance=TOLERANCE, per_run=table(
            ["Run", "Attack", "Windows", "Without models", "Alerts", "Incidents", "False incidents", "Differences"], rows),
        pump_on=int((pump == 1).sum()), pump_off=int((pump == 0).sum()),
        attacks=table(["Attack", "PLC", "Length", "Time to detect", "Inputs that fired"], attack_rows),
        detection=detection_table(results), windows=len(latencies), median=latency["median"], p99=latency["p99"],
        longest=latency["max"], target=TARGET_MS))
    for line in problems:
        print(line)
    print(f"{len(run_ids)} runs, {len(problems)} differences, longest window {latency['max']:.1f} ms, "
          f"wrote {OUT / 'live' / 'README.md'}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation.trigger", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("choose", help="choose the common thresholds on validation and measure the trigger")
    stored = commands.add_parser("runs", help="compare stored runs with the offline calculation")
    stored.add_argument("run_ids", nargs="+", metavar="RUN_ID")
    args = parser.parse_args(argv)
    with mlflow_session(parser):
        from mlflow import MlflowClient

        models = champions(MlflowClient())
        try:
            if args.command == "choose":
                choose_command(models)
            else:
                runs_command(models, args.run_ids)
        except KeyError as exc:
            raise ValueError(f"an environment variable is not set: {exc}") from None
        except (psycopg.Error, yaml.YAMLError) as exc:
            raise ValueError(str(exc)) from None


if __name__ == "__main__":
    main()
