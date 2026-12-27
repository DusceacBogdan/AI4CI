"""M1, the network anomaly detector: python -m training.m1 (Milestone 2, sections 4.1 and 5.3)

An Isolation Forest learns the Modbus features of normal windows, so its score
says how unusual a window is. It never sees a label. The alarm threshold is
chosen on the validation runs. The run goes to MLflow and the results to
docs/results/m1/.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from math import inf, isinf
from pathlib import Path
from statistics import median
from typing import Iterable

import joblib
import numpy as np
import pyarrow as pa
import sklearn
from sklearn.ensemble import IsolationForest

from etl.snapshots import NORMAL, Snapshot, attack_free
from evaluation.baselines import (
    ANY_COMMAND, PLAN_RULES, SNAPSHOTS, detection_table, load_snapshots, source_lines, sources, static_rules, table,
    write_results,
)
from evaluation.metrics import alarm_columns, count_alarms, detection_metrics, simulated_days
from features.windows import FEATURE_VERSION

# Left out: unknown_source_commands is always 0 in training, and a tree never splits on a constant.
# in_maintenance is rare, so with it planned maintenance looks unusual.
FEATURES = ("reads", "writes_single", "writes_multiple", "exceptions", "sources", "registers", "new_source_registers",
            "write_gap_min_s", "unplanned_writes")
# Every tree sees all rows. With the default of 256 rows many floods and scans are missed.
PARAMETERS = {"n_estimators": 100, "max_samples": 1.0}
RANDOM_STATE = 0
# False alarms per simulated day that the threshold may give on validation. On 20 other days (seeds 41 to 60) all
# random states below find every scan at 3. At 1 per day, most of them find none.
LIMIT = 3
LIMITS = (0, 1, LIMIT, 10)  # for the tables of the trade-off
RANDOM_STATES = range(10)  # for the table that is the reason for the limit
VALIDATION = ("validation", "validation_known_source")
OUT = Path("docs/results/m1")
EXPERIMENT = "m1"
CHART = "score-one-day.png"


def matrix(rows: pa.Table, features: Iterable[str]) -> np.ndarray:
    return np.column_stack([rows[name].to_numpy() for name in features])


def fit(train: Snapshot, random_state: int = RANDOM_STATE) -> dict:
    """What serving needs, still without a threshold."""
    model = IsolationForest(**PARAMETERS, random_state=random_state, n_jobs=-1)
    model.fit(matrix(train.table, FEATURES)[attack_free(train)])
    model.n_jobs = None  # for the few rows of one window, threads cost more time than they save
    return {"model": model, "features": FEATURES, "feature_version": FEATURE_VERSION, "threshold": inf,
            "sklearn_version": sklearn.__version__}


def score(artifact: dict, rows: pa.Table) -> np.ndarray:
    """One score per row, higher is more unusual. A window is flagged from artifact["threshold"] on."""
    return -artifact["model"].score_samples(matrix(rows, artifact["features"]))


def load(path: Path) -> dict:
    """Read the file of a trained M1. Raises ValueError if it needs other features than this code computes."""
    # This runs code from the file. Load only files from our own model registry.
    artifact = joblib.load(path)
    if artifact["feature_version"] != FEATURE_VERSION:
        raise ValueError(f"the model needs feature version {artifact['feature_version']}, "
                         f"this code has {FEATURE_VERSION}")
    return artifact


def find_threshold(snapshot: Snapshot, scores: np.ndarray, limit: float) -> float:
    """Searching down from the highest score, the last one before this many false alarms per day are first exceeded.

    Infinite if even the highest score exceeds the limit. Lower scores can be
    within the limit again, because alarms merge: flagging every row gives only
    a few long alarms.
    """
    columns, days, threshold = alarm_columns(snapshot), simulated_days(snapshot), inf
    for candidate in np.unique(scores)[::-1]:
        if count_alarms(*columns, scores >= candidate)[1] / days > limit:
            break
        threshold = float(candidate)
    return threshold


def at_limits(artifact: dict, snapshots: dict[str, Snapshot], limits: Iterable[float]) -> dict:
    """{limit: {"threshold": t, split: metrics}}. Every threshold comes from validation, also for the other split."""
    scores = {split: score(artifact, snapshots[split].table) for split in VALIDATION}
    results = {}
    for limit in limits:
        threshold = find_threshold(snapshots["validation"], scores["validation"], limit)
        results[limit] = {"threshold": None if isinf(threshold) else threshold, **{
            split: detection_metrics(snapshots[split], scores[split] >= threshold) for split in VALIDATION}}
    return results


def scoring_time_ms(artifact: dict, rows: pa.Table, windows: int = 200) -> dict:
    """Time to score the three rows of one window, as the online trigger will have to."""
    starts, times = rows["window_start"].to_numpy(), []
    for start in np.unique(starts)[:windows]:
        window = rows.take(np.flatnonzero(starts == start))
        begin = time.perf_counter()
        score(artifact, window)
        times.append((time.perf_counter() - begin) * 1000)
    return {"median": median(times), "max": max(times)}


def draw(artifact: dict, snapshot: Snapshot, path: Path) -> bool:
    """The scores of the first run, one panel per PLC. False if matplotlib is not installed."""
    try:
        import matplotlib
    except ImportError:
        return False
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    blue, orange, text, muted, grid, band = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#d4d4d4"
    run_id, threshold = snapshot.manifest["run_ids"][0], artifact["threshold"]
    runs, plcs, starts = (snapshot.column(name) for name in ("run_id", "plc_id", "window_start"))
    scores = score(artifact, snapshot.table)
    style = {"font.size": 10, "text.color": text, "axes.labelcolor": muted, "axes.edgecolor": grid,
             "xtick.color": muted, "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(style):
        fig, axes = plt.subplots(3, 1, figsize=(11, 7.6), sharex=True, sharey=True)
        for ax, plc in zip(axes, sorted(set(plcs))):
            mine = (runs == run_id) & (plcs == plc)
            flagged = mine & (scores >= threshold)
            for i, a in enumerate(a for a in snapshot.attacks if (a.run_id, a.target_plc) == (run_id, plc)):
                ax.axvspan(a.start_ts, a.end_ts, color=band, linewidth=2, zorder=0)  # the edge keeps one minute visible
                ax.text(a.start_ts, 1.01 + i % 2 * 0.08, a.attack_type.value.replace("_", " "), color=muted, fontsize=9,
                        va="bottom", transform=ax.get_xaxis_transform())  # in two rows, so that neighbours do not touch
            ax.plot(starts[mine], scores[mine], color=blue, linewidth=0.8)
            ax.plot(starts[flagged], scores[flagged], "o", color=orange, markersize=5, label="flagged window")
            if not isinf(threshold):
                ax.axhline(threshold, color=muted, linewidth=1, linestyle="--", label="threshold")
            ax.set_ylabel(f"Score, {plc}")
            ax.margins(x=0.01)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=2, frameon=False)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz="UTC"))
        axes[-1].set_xlabel("Simulated time (UTC)")
        fig.suptitle(f"M1 score of every window, run {run_id} of validation (shaded: attacks)", x=0.01, ha="left",
                     color=text, fontsize=12)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return True


README = """# M1: network anomaly detector

With a threshold for at most {limit} false alarms per simulated day, M1 detects {m1[detected]} of {m1[attacks]} attacks on `validation`, at {m1[false_alarms_per_day]:.1f} false alarms per day. The simple rule "any command from an unknown address" detects {any_rule[detected]}, at {any_rule[false_alarms_per_day]:.1f}, and the static rules of the plan detect {plan_rule[detected]}, at {plan_rule[false_alarms_per_day]:.1f}.

Where reconnaissance and flood come from the address of the HMI, M1 detects {known[detected]} of {known[attacks]} at {known[false_alarms_per_day]:.1f} false alarms per day, the address rule {known_any_rule[detected]} at {known_any_rule[false_alarms_per_day]:.1f} and the rules of the plan {known_plan_rule[detected]} at {known_plan_rule[false_alarms_per_day]:.1f}.

- **The numbers are optimistic.** The threshold was chosen on the same validation runs. In trials on 20 other days (seeds 41 to 60), it gave 3.0 to 3.4 false alarms per day, depending on the random state. The test runs are not used yet.
- **The false alarms are measured once, not twice.** Both validation splits have the same normal traffic.
- **M1 does not see written values.** To it, a malicious setpoint and the write of a spoofing attack look like an ordinary operator write. Finding them is the job of M2.

Written by `python -m training.m1`. All numbers are in [summary.json](summary.json). MLflow run: `{mlflow_run}`, experiment `{experiment}`.

{sources}

## Next to the static rules

Per attack type: attacks detected, and in brackets the median time from the start of the attack to the end of the first flagged window. Online, every detection comes 5 s later, because a window closes 5 s after its end. An alarm that starts up to 5 minutes before an attack counts as true if the attack is flagged too. The [baselines](../baselines/README.md) explain the columns and the rules.

On `validation`:

{validation}

On `validation_known_source`, where reconnaissance and flood come from the address of the HMI:

{known_source}

## Why at most {limit} false alarms per day

The same training with random states {first_state} to {last_state}, each with its own threshold: attacks detected as median (lowest to highest).

{states}

With a limit of 1 per day, the random state alone decides how many attacks M1 finds on `validation`: {found_at_1}. With {limit} per day the number is {found_at_limit}. The trained model has random state {random_state}, which was fixed in advance.

The cause: a tree cannot tell how far a value lies outside the range it saw in training. So a scan gets almost the same score as a rare normal window, and small differences between the trees decide which of the two is higher. Of the {false_windows} flagged normal windows on `validation`, {planned} lie in a planned maintenance window.

## Recall at other false alarm limits

Every threshold comes from `validation`: searching down from the highest score, it is the last one before the limit is first exceeded. The same threshold is applied to `validation_known_source`, so its false alarms can exceed the limit.

On `validation`:

{limits_validation}

On `validation_known_source`:

{limits_known_source}

## Score over one validation day

{chart}

## Model

- Isolation Forest, {trees} trees, every tree sees all {rows} attack-free rows of `train`. One model for all PLCs.
- Features: {features}.
- The features and the number of rows per tree were chosen in trials on seeds 41 to 56, which belong to no split.
- Threshold: {threshold} (a higher score is more unusual).
- Scoring the three rows of one window takes {ms[median]:.1f} ms (median of 200 windows, longest {ms[max]:.1f} ms). The plan allows 100 ms per window for the whole trigger.
- The model file holds the model, the feature names in order, the feature version, the threshold and the scikit-learn version.
"""


def random_state_spread(snapshots: dict[str, Snapshot]) -> dict:
    """{limit: {split: attacks detected for each random state}}"""
    detected = {limit: {split: [] for split in VALIDATION} for limit in LIMITS}
    for state in RANDOM_STATES:
        for limit, result in at_limits(fit(snapshots["train"], state), snapshots, LIMITS).items():
            for split in VALIDATION:
                detected[limit][split].append(result[split]["detected"])
    return detected


def train(snapshots: dict[str, Snapshot], out: Path) -> dict:
    """Train M1, measure it, log everything to the current MLflow experiment and then write the results to out."""
    import mlflow

    with mlflow.start_run() as run, tempfile.TemporaryDirectory() as folder:
        path, results = Path(folder) / "m1.joblib", Path(folder) / "results"
        artifact = fit(snapshots["train"])
        limits = at_limits(artifact, snapshots, LIMITS)
        artifact["threshold"] = inf if limits[LIMIT]["threshold"] is None else limits[LIMIT]["threshold"]
        joblib.dump(artifact, path, compress=3)
        artifact = load(path)  # measure the file, not the object

        flags = {split: score(artifact, snapshots[split].table) >= artifact["threshold"] for split in VALIDATION}
        m1 = {split: detection_metrics(snapshots[split], flags[split]) for split in VALIDATION}
        false = flags["validation"] & (snapshots["validation"].column("label") == NORMAL)
        planned = false & (snapshots["validation"].column("in_maintenance") == 1)
        rules = {split: {name: detection_metrics(snapshots[split], by_rule) for name, by_rule
                         in static_rules(snapshots[split]).items() if name in (PLAN_RULES, ANY_COMMAND)}
                 for split in VALIDATION}
        states, ms = random_state_spread(snapshots), scoring_time_ms(artifact, snapshots["validation"].table)
        parameters = {
            **PARAMETERS, "random_state": RANDOM_STATE, "features": ",".join(FEATURES),
            "feature_version": FEATURE_VERSION, "sklearn_version": artifact["sklearn_version"],
            "max_false_alarms_per_day": LIMIT, "train_rows": int(attack_free(snapshots["train"]).sum()),
        }
        summary = {
            "mlflow_run_id": run.info.run_id, "parameters": parameters, "threshold": limits[LIMIT]["threshold"],
            "snapshots": sources(snapshots), "m1": m1,
            "flagged_normal_windows": {"false_windows": int(false.sum()), "planned": int(planned.sum())},
            "static_rules": rules, "at_limits": limits,
            "detected_per_random_state": {"random_states": list(RANDOM_STATES), **states}, "scoring_time_ms": ms,
        }
        drawn = draw(artifact, snapshots["validation"], results / CHART)
        write_results(results, summary, readme(snapshots, summary, drawn))

        mlflow.log_params({**parameters, **{f"{name}_{key}": str(s[key]) for name, s in summary["snapshots"].items()
                                            for key in ("seeds", "git_commit", "git_dirty")}})
        mlflow.log_metrics({"threshold": artifact["threshold"], "scoring_time_ms": ms["median"], **{
            f"{split}_{name}": value for split in VALIDATION for name, value in flat(m1[split]).items()}})
        mlflow.log_artifact(str(path), "model")
        mlflow.log_artifacts(str(results), "results")
        # Only now, so that a failed run leaves the old results complete.
        (out / CHART).unlink(missing_ok=True)  # without matplotlib there is no new one
        shutil.copytree(results, out, dirs_exist_ok=True)
    return summary


def flat(metrics: dict) -> dict[str, float]:
    """The metrics as single numbers for MLflow, without those that are None."""
    numbers = {name: value for name, value in metrics.items() if name != "per_type"}
    numbers |= {f"recall_{kind}": r["detected"] / r["attacks"] for kind, r in metrics["per_type"].items()}
    return {name: value for name, value in numbers.items() if value is not None}


def readme(snapshots: dict[str, Snapshot], summary: dict, drawn: bool) -> str:
    m1, rules, limits = summary["m1"], summary["static_rules"], summary["at_limits"]
    states = {limit: summary["detected_per_random_state"][limit] for limit in LIMITS}
    attacks = m1["validation"]["attacks"]

    def found(limit: float) -> str:
        return " to ".join(map(str, sorted({min(states[limit]["validation"]), max(states[limit]["validation"])})))

    def spread(detected: list[int]) -> str:
        return f"{median(detected):g} of {attacks} ({min(detected)} to {max(detected)})"

    def by_limit(split: str) -> str:
        return detection_table({f"M1, at most {limit} per day": limits[limit][split] for limit in LIMITS})

    return README.format(
        limit=LIMIT, m1=m1["validation"], known=m1["validation_known_source"],
        any_rule=rules["validation"][ANY_COMMAND], plan_rule=rules["validation"][PLAN_RULES],
        known_any_rule=rules["validation_known_source"][ANY_COMMAND],
        known_plan_rule=rules["validation_known_source"][PLAN_RULES],
        random_state=RANDOM_STATE, first_state=RANDOM_STATES[0], last_state=RANDOM_STATES[-1],
        found_at_1=found(1), found_at_limit=found(LIMIT),
        mlflow_run=summary["mlflow_run_id"], experiment=EXPERIMENT, sources=source_lines(snapshots),
        validation=detection_table({"M1": m1["validation"], **rules["validation"]}),
        known_source=detection_table({"M1": m1["validation_known_source"], **rules["validation_known_source"]}),
        limits_validation=by_limit("validation"), limits_known_source=by_limit("validation_known_source"),
        states=table(
            ["False alarm limit", *(f"`{split}`" for split in VALIDATION)],
            [[f"{limit} per day", *(spread(states[limit][split]) for split in VALIDATION)] for limit in LIMITS]),
        chart=f"![M1 score over one day]({CHART})" if drawn else "No chart: matplotlib was not installed.",
        trees=PARAMETERS["n_estimators"], rows=summary["parameters"]["train_rows"],
        features=", ".join(f"`{name}`" for name in FEATURES), ms=summary["scoring_time_ms"],
        threshold="none, nothing is flagged" if summary["threshold"] is None else f"{summary['threshold']:.4f}",
        **summary["flagged_normal_windows"])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training.m1", description="Train and measure M1.")
    parser.parse_args(argv)
    if "@" in os.environ.get("MLFLOW_TRACKING_URI", ""):  # MLflow prints the address, also when all goes well
        parser.exit(2, "error: MLFLOW_TRACKING_URI must not hold a user or password. "
                       "Set MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD instead\n")
    # Without these, MLflow repeats a failed request for minutes.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")  # seconds

    try:
        import mlflow  # here, because it takes a second and only the training needs it
        from mlflow.exceptions import MlflowException
        from requests import RequestException

        if not os.environ.get("MLFLOW_TRACKING_URI"):
            mlflow.set_tracking_uri(f"http://localhost:{os.environ.get('MLFLOW_PORT', '5001')}")
        mlflow.set_experiment(EXPERIMENT)
        summary = train(load_snapshots(SNAPSHOTS), OUT)
    except KeyboardInterrupt:
        parser.exit(130, "interrupted\n")
    except (MlflowException, RequestException):  # the message may quote the address, so do not print it
        parser.exit(2, "error: MLflow does not answer or refused the request. "
                       "Start it with docker compose up -d mlflow, or set MLFLOW_TRACKING_URI\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {' '.join(str(exc).split())}\n")
    for split in VALIDATION:
        r = summary["m1"][split]
        print(f"{split}: {r['detected']}/{r['attacks']} attacks, {r['false_alarms_per_day']:.1f} false alarms per day")
    print(f"wrote {OUT / 'README.md'} and MLflow run {summary['mlflow_run_id']}")


if __name__ == "__main__":
    main()
