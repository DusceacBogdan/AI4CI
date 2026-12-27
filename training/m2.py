"""M2, the process twin: python -m training.m2 (Milestone 2, sections 4.1 and 5.3)

Fits the models of models/m2.py on attack-free windows of train and sweep. The alarm thresholds are chosen on the
validation runs. The run goes to MLflow and the results to docs/results/m2/.
"""

from __future__ import annotations

import tempfile
import time
from math import inf, isinf
from pathlib import Path
from statistics import median
from typing import Iterable, Optional

import joblib
import numpy as np
import pyarrow as pa
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from etl.snapshots import Snapshot, attack_free
from evaluation.baselines import (
    HORIZONS, SETPOINT, SNAPSHOTS, detection_table, load_snapshots, source_lines, sources, static_rules, table,
    write_results,
)
from evaluation.m2 import AFTER, DEFAULT_DOSE, HIGH_DOSE, OUTFLOW, against_physics, errors
from evaluation.metrics import (
    alarm_columns, count_alarms, detection_metrics, longest_false_alarm_min, simulated_days,
)
from features.windows import FEATURE_VERSION
from models import load
from models.m2 import (
    ALARM_SENSORS, AS_CHANGE, AVERAGED, CHLORINE, GAP_COLUMNS, INPUTS, INPUTS_OF, SENSOR_COLUMNS, SENSORS, STATE, flag,
    inputs, on_the_line, plant_windows, score,
)
from training import m1
from training.command import publish, run_training

ALARM_PLCS = tuple(SENSOR_COLUMNS[sensor][0] for sensor in ALARM_SENSORS)
TRAINING = ("train", "sweep")
VALIDATION = m1.VALIDATION
MEASURED = (*VALIDATION, "trial")  # nothing is chosen on trial
FALSE_ALARMS = ("validation", "trial")  # the other validation split has the same normal traffic
SPLITS = (*TRAINING, *MEASURED, "sweep_validation")
# Nothing here is random: no early stopping, and too few rows for the drawn sample that finds the bins.
PARAMETERS = {"max_iter": 200, "learning_rate": 0.1, "early_stopping": False}
# False alarms per simulated day that the thresholds may give on validation. In the trials before the build (seeds 41 to
# 80) a limit of 3 found the same spoofing attacks.
LIMIT = 1
LIMITS = (0.5, LIMIT, 2, 3)  # for the tables of the trade-off
MAX_FLAGGED = 0.05  # share of the attack-free rows of a PLC
RESAMPLES = range(5)  # random states that draw the training days again
SWEEP_HORIZONS = (1, 2, 5, 10, 20)  # windows
SPOOFING, MALICIOUS = "sensor_spoofing", "malicious_setpoint"
OUT = Path("docs/results/m2")
EXPERIMENT = "m2"
CHART = "score-one-day.png"


def training_pairs(snapshots: dict[str, Snapshot], resample: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """The inputs of every attack-free pair of windows of train and sweep, and the state of its second window."""
    rng, x, y = np.random.default_rng(resample), [], []
    for name in TRAINING:
        windows = plant_windows(snapshots[name].table)
        free = attack_free(snapshots[name])[windows.rows].all(axis=1)
        before = windows.ahead(1)
        before = before[free[before] & free[before + 1]]
        if resample is not None:
            days = np.unique(windows.run)
            before = np.concatenate([before[windows.run[before] == day] for day in rng.choice(days, len(days))])
        x.append(inputs(windows.state[before], windows.settings[before], windows.settings[before + 1]))
        y.append(windows.state[before + 1])
    return np.concatenate(x), np.concatenate(y)


def fit(snapshots: dict[str, Snapshot], resample: Optional[int] = None) -> dict:
    """What serving needs, still without thresholds.

    resample: a random state. It draws the days of each split again with replacement, to measure the spread.
    """
    (x, y), models = training_pairs(snapshots, resample), {}
    for i, target in enumerate(STATE):
        value = y[:, i] - x[:, INPUTS.index(target)] if target in AS_CHANGE else y[:, i]
        known, columns = ~np.isnan(value), [INPUTS.index(name) for name in INPUTS_OF[target]]
        if target == CHLORINE:  # trees copy a line in steps, so they get only what the line leaves over
            weights = np.linalg.lstsq(x[known][:, GAP_COLUMNS], value[known], rcond=None)[0]
            value = value - on_the_line(x, weights)
        models[target] = HistGradientBoostingRegressor(**PARAMETERS).fit(x[known][:, columns], value[known])
    return {"models": models, "gap_weights": weights, "inputs": INPUTS_OF, "as_change": AS_CHANGE,
            "feature_version": FEATURE_VERSION, "training_pairs": len(x),
            "thresholds": dict.fromkeys(ALARM_SENSORS, inf), "sklearn_version": sklearn.__version__}


def lowest_thresholds(snapshot: Snapshot, scores: np.ndarray, plc: str, most: int) -> list[float]:
    """For 0, 1, ... up to most false alarms: the lowest threshold that gives no more of them.

    It also flags at most 5% of the attack-free rows of the PLC. Infinite if there is none. scores: one per row, of a
    sensor of this PLC. The search goes over all scores. It does not stop where the limit is first exceeded, as that
    of M1 does: a lost write gives a long, even residual, and a threshold close to it cuts one alarm into many.
    """
    normal = -np.sort(-scores[attack_free(snapshot) & (snapshot.column("plc_id") == plc)])  # NaN goes last
    too_low = normal[int(MAX_FLAGGED * len(normal))]  # more than 5% of the rows reach this score
    columns, lowest = alarm_columns(snapshot), np.full(most + 1, inf)
    for candidate in np.unique(scores[scores > too_low])[::-1]:
        lowest[count_alarms(*columns, scores >= candidate)[1]:] = candidate
    return lowest.tolist()


def find_thresholds(snapshot: Snapshot, scores: np.ndarray, limits: Iterable[float]) -> dict[float, dict[str, float]]:
    """{limit: {sensor: threshold}}. Every sensor may give the same number of false alarms: the largest number for
    which all of them together stay within the limit of false alarms per day.
    """
    columns, days, results = alarm_columns(snapshot), simulated_days(snapshot), {}
    lowest = {sensor: lowest_thresholds(snapshot, scores[:, SENSORS.index(sensor)], SENSOR_COLUMNS[sensor][0],
                                        int(max(limits) * days)) for sensor in ALARM_SENSORS}
    for limit in limits:
        for allowed in range(int(limit * days) + 1):
            thresholds = {sensor: lowest[sensor][allowed] for sensor in ALARM_SENSORS}
            if count_alarms(*columns, flag(scores, thresholds))[1] / days > limit:
                break
            results[limit] = thresholds
    return results


def finite(thresholds: dict[str, float]) -> dict[str, Optional[float]]:
    """For JSON, which has no infinity."""
    return {sensor: None if isinf(threshold) else threshold for sensor, threshold in thresholds.items()}


def resampled(snapshots: dict[str, Snapshot]) -> list[dict]:
    """Fit, thresholds and detection again for every draw of the training days."""
    results = []
    for state in RESAMPLES:
        artifact = fit(snapshots, state)
        scores = {split: score(artifact, snapshots[split].table) for split in ("validation", "trial")}
        thresholds = find_thresholds(snapshots["validation"], scores["validation"], (LIMIT,))[LIMIT]
        results.append({"random_state": state, "thresholds": finite(thresholds), **{
            split: detection_metrics(snapshots[split], flag(scores[split], thresholds)) for split in scores}})
    return results


def single_days(snapshot: Snapshot, flags: np.ndarray) -> list[dict]:
    """What one day gives: false alarms and spoofing attacks, for every run of the snapshot."""
    runs, days = snapshot.column("run_id"), []
    for run in np.unique(runs):
        mine = runs == run
        result = detection_metrics(Snapshot(snapshot.table.filter(pa.array(mine)),
                                            [a for a in snapshot.attacks if a.run_id == run], {}), flags[mine])
        days.append({"run_id": run, "false_alarms": result["false_alarms"], "spoofing": result["per_type"][SPOOFING]})
    return days


def false_alarm_size(snapshot: Snapshot, flags: np.ndarray) -> dict:
    """How long false alarms last, which their number does not show. Shares only for the PLCs that can raise one."""
    free, plcs = attack_free(snapshot), snapshot.column("plc_id")
    return {"longest_min": longest_false_alarm_min(snapshot, flags), "flagged_share_of_attack_free_rows": {
        plc: float(flags[free & (plcs == plc)].mean()) for plc in ALARM_PLCS}}


def scoring_time_ms(artifact: dict, snapshot: Snapshot, windows: int = 200) -> dict:
    """Time to score the newest window, from the rows that the online trigger will hold."""
    rows, times = plant_windows(snapshot.table).rows, []
    for i in range(min(windows, len(rows) - AVERAGED)):
        held = snapshot.table.take(rows[i:i + AVERAGED + 1].ravel())  # the first window has no residual
        begin = time.perf_counter()
        flag(score(artifact, held), artifact["thresholds"])
        times.append((time.perf_counter() - begin) * 1000)
    return {"median": median(times), "max": max(times)}


README = """# M2: process twin

With thresholds for at most {limit} false alarm per simulated day, M2 detects {spoofing[detected]} of {spoofing[attacks]} spoofing attacks on `validation`, at {m2[false_alarms_per_day]:.1f} false alarms per day. The best static rule detects {rule_spoofing} of them and M1 {m1_spoofing}. On the {days} days of `trial`, on which nothing was chosen, M2 detects {trial_spoofing[detected]} of {trial_spoofing[attacks]} at {trial[false_alarms_per_day]:.1f} false alarms per day.

On `validation`, the prediction error of M2 is lower than that of persistence for {better_first} of {sensors} sensors at {first} window ahead, and for {better_last} of {sensors} at {last} windows ahead. In the comparison with the plant physics, chlorine is at most {chlorine_gap[0]:.3f} mg/L off after {after[0]} windows and {chlorine_gap[1]:.3f} mg/L after {after[1]}.

- **The choice of the alarm sensors uses knowledge of the simulated attacks.** Only chlorine at PLC-2 and pressure at PLC-3 raise an alarm, because each follows a setpoint directly. The residual of a falsified tank level or flow raises no alarm.
- **M2 does not replace the rule for malicious setpoints.** It is told the setpoint in force, so a dangerous dose with the expected effect is no mismatch. On `validation`, the rule "setpoint in force outside the operator range" detects {rule_malicious[validation]}, M2 {malicious[validation]}. On `trial`, the rule detects {rule_malicious[trial]}, M2 {malicious[trial]}. What M2 can see is a mismatch around the attack: a write that was lost from the log, or the step at its start or end, which happens inside a window while M2 expects the effect of a whole one. A small step can stay hidden, and so can one at the start of a window.
- **A false alarm can count once and still last long.** The longest one: {longest[validation]} on `validation`, {longest[trial]} on `trial`. Share of the attack-free windows that are flagged: {shares[validation]} on `validation`, {shares[trial]} on `trial`. An attack during a running false alarm at the same PLC counts as detected, and the alarm then no longer counts as false.
- **The numbers on `validation` can be optimistic.** The thresholds were chosen on the same runs. The ones on `trial` are not affected by that. The training does not use the test runs.
- **The false alarms on the two validation splits are one measurement, not two.** Both have the same normal traffic.

Written by `python -m training.m2`. All numbers are in [summary.json](summary.json). MLflow run: `{mlflow_run}`, experiment `{experiment}`.

{sources}

## Next to the static rules and M1

Per attack type: attacks detected, and in brackets the median time from the start of the attack to the end of the first flagged window. Online, every detection comes 5 s later, because a window closes 5 s after its end. The [baselines](../baselines/README.md) explain the columns and the rules. M1 has its own limit of {m1_limit} false alarms per day.

On `validation`:

{validation}

On `validation_known_source`, where reconnaissance and flood come from the address of the HMI:

{known_source}

## Other false alarm limits

The threshold of a sensor is the lowest one with at most *k* false alarms on `validation` and at most {max_flagged:.0%} of the attack-free rows of its PLC flagged. *k* is the same for both sensors, and the largest for which both together stay within the limit. The published model has the limit of {limit} per day. It was settled in the trials before the build (seeds 41 to 80), where a limit of 3 found the same spoofing attacks. Here, on `validation`, the limit of {limit} finds {spoofing[detected]} of {spoofing[attacks]} and a limit of {highest_limit} finds {highest_spoofing}.

{thresholds}

On `validation`:

{limits_validation}

On `validation_known_source`, with the same thresholds:

{limits_known_source}

## The `trial` days

Nothing was chosen on them. `trial` has the scenario of the test runs: the four attacks and spoofing at PLC-3 as well. The threshold of M1 comes from `validation` too.

{trial_table}

On single days: {day_false} false alarms, and {day_spoofing} of {per_day} spoofing attacks detected.

## Spread over the training days

The training has no randomness. So the days of `train` and `sweep` are drawn again with replacement, and each draw gets its own models and thresholds.

{spread}

## Prediction errors

Mean absolute error of M2, in brackets the one of persistence ("the sensor keeps its value"). One window is 30 s. M2 gets the setpoints and safe mode that were recorded in the windows ahead, persistence does not use them. The outflow follows the water demand, which neither of them knows.

On the attack-free rows of `validation`, over the same pairs of windows as in the baselines:

{errors_validation}

{persistence_validation}

On `sweep_validation`, where every setpoint is stepped over its full range:

{errors_sweep}

{persistence_sweep}

## Next to the plant physics

The equations of the simulator without noise, with a constant demand and a tank level of 3.2 m at the start. M2 first, in brackets the plant.

Chlorine (mg/L) after a change of the dose from {default_dose} g/h, with the intake pump running and stopped. In still water, the dose does not move chlorine:

{doses}

After safe mode starts on one PLC, with a dose of {high_dose} g/h before and the intake running:

{safe_mode}

The largest differences are {chlorine_gap[0]:.3f} mg/L of chlorine and {outflow_gap[0]:.2f} L/s of outflow after {after[0]} windows, and {chlorine_gap[1]:.3f} mg/L and {outflow_gap[1]:.2f} L/s after {after[1]}.

## Score over one validation day

{chart}

## Model

- One gradient boosting model for each of the {sensors} sensors and 3 pumps, {trees} trees each, trained on {windows} pairs of attack-free windows of `train` and `sweep`.
- Inputs: the state of the window before, the setpoints in force and safe mode in the predicted window and their change, and the dose gap before and after the change. The dose gap is the distance between chlorine and the value that the dose and the flow lead to in the end.
- Chlorine stays unchanged while the intake pump is off, because it does not move in still water. While the pump runs, it is a straight line on the two gaps, fitted by least squares, plus the trees for what is left over. The trees alone would copy the line in steps. They do not see the dose itself, only the gaps.
- The models of flow, level, pressure and pumps do not see chlorine, pH or the dosing setpoints, because the dose does not move water. The dosing pump sees its own mode.
- The sweeps are needed for two reasons. They show doses that operators never use. And no write is lost in them. The plant applies a write that the log misses, so the recorded setpoint keeps its old value and does not fit the sensor until the next write. Spoofing also looks like a lasting mismatch, so M2 must not learn to expect one.
- Score of a sensor: its residual averaged with its sign over the last {averaged} windows, without the sign.
- The design was chosen in trials on seeds 41 to 90. The seeds of `trial` were used there only as sweep days, never with attacks.
- Scoring one window takes {ms[median]:.1f} ms (median of 200 windows, longest {ms[max]:.1f} ms). The plan allows 100 ms per window for the whole trigger.
- The model file holds the models, the line of chlorine, the names of their inputs and targets, the feature version, the thresholds, the number of training pairs and the scikit-learn version.
"""


def train(snapshots: dict[str, Snapshot], out: Path) -> dict:
    """Train M2, measure it, log everything to the current MLflow experiment and then write the results to out."""
    import mlflow

    with mlflow.start_run() as run, tempfile.TemporaryDirectory() as folder:
        path, results, validation = Path(folder) / "m2.joblib", Path(folder) / "results", snapshots["validation"]
        artifact = fit(snapshots)
        thresholds = find_thresholds(validation, score(artifact, validation.table), LIMITS)
        artifact["thresholds"] = thresholds[LIMIT]
        joblib.dump(artifact, path, compress=3)
        artifact = load(path)  # measure the file, not the object

        scores = {split: score(artifact, snapshots[split].table) for split in MEASURED}
        flags = {split: flag(scores[split], artifact["thresholds"]) for split in MEASURED}
        m2 = {split: detection_metrics(snapshots[split], flags[split]) for split in MEASURED}
        m1_artifact = m1.fit(snapshots["train"])
        m1_scores = {split: m1.score(m1_artifact, snapshots[split].table) for split in MEASURED}
        m1_threshold = m1.find_threshold(validation, m1_scores["validation"], m1.LIMIT)
        parameters = {
            **PARAMETERS, "feature_version": FEATURE_VERSION, "sklearn_version": artifact["sklearn_version"],
            "alarm_sensors": ",".join(ALARM_SENSORS), "max_false_alarms_per_day": LIMIT,
            "max_flagged_share": MAX_FLAGGED, "averaged_windows": AVERAGED,
            "training_pairs": artifact["training_pairs"],
        }
        summary = {
            "mlflow_run_id": run.info.run_id, "parameters": parameters, "thresholds": finite(artifact["thresholds"]),
            "snapshots": sources(snapshots), "m2": m2,
            "m1": {split: detection_metrics(snapshots[split], m1_scores[split] >= m1_threshold) for split in MEASURED},
            "static_rules": {split: {name: detection_metrics(snapshots[split], by_rule) for name, by_rule
                                     in static_rules(snapshots[split]).items()} for split in MEASURED},
            "at_limits": {limit: {"thresholds": finite(chosen), **{
                split: detection_metrics(snapshots[split], flag(scores[split], chosen)) for split in VALIDATION}}
                for limit, chosen in thresholds.items()},
            "false_alarms": {split: false_alarm_size(snapshots[split], flags[split]) for split in FALSE_ALARMS},
            "trial_days": single_days(snapshots["trial"], flags["trial"]), "resampled": resampled(snapshots),
            "errors": {"validation": errors(artifact, validation, HORIZONS),
                       "sweep_validation": errors(artifact, snapshots["sweep_validation"], SWEEP_HORIZONS)},
            "against_physics": against_physics(artifact), "scoring_time_ms": scoring_time_ms(artifact, validation),
        }
        panels = [(SENSOR_COLUMNS[sensor][0], label, scores["validation"][:, SENSORS.index(sensor)],
                   artifact["thresholds"][sensor])
                  for sensor, label in zip(ALARM_SENSORS, ("Chlorine, PLC-2 (mg/L)", "Pressure, PLC-3 (bar)"))]
        drawn = m1.draw_day("M2 score", validation, panels, results / CHART, sharey=False)
        write_results(results, summary, readme(snapshots, summary, drawn))

        metrics = {"scoring_time_ms": summary["scoring_time_ms"]["median"],
                   **{f"threshold {sensor}": threshold for sensor, threshold in artifact["thresholds"].items()},
                   **{f"{split}_{name}": value for split in MEASURED for name, value in m1.flat(m2[split]).items()},
                   **{f"{split}_mae_{h} {r['plc_id']} {r['sensor']}": value for split, by_sensor
                      in summary["errors"].items() for r in by_sensor for h, value in r["m2"].items()}}
        publish(path, results, out, CHART, parameters, metrics, summary["snapshots"])
    return summary


def readme(snapshots: dict[str, Snapshot], summary: dict, drawn: bool) -> str:
    m2, rules, limits, physics = (summary[key] for key in ("m2", "static_rules", "at_limits", "against_physics"))
    mae, days = summary["errors"], summary["trial_days"]

    def span(values: list[int]) -> str:
        return " to ".join(map(str, sorted({min(values), max(values)})))

    def longest(split: str) -> str:
        minutes = summary["false_alarms"][split]["longest_min"]
        return f"{minutes:g} minutes" if minutes else "none"

    def shares(split: str) -> str:
        return " and ".join(f"{share:.1%} at {plc}" for plc, share in
                            summary["false_alarms"][split]["flagged_share_of_attack_free_rows"].items())

    def found(result: dict) -> str:
        return f"{result['per_type'][SPOOFING]['detected']}/{result['per_type'][SPOOFING]['attacks']}"

    def malicious(result: dict) -> str:
        r = result["per_type"][MALICIOUS]
        delay = r["median_time_to_detect_s"]
        time_needed = "" if delay is None else f" (median time to detect {delay:.0f} s)"
        return f"{r['detected']} of {r['attacks']}{time_needed}"

    def numbers(thresholds: dict) -> list[str]:
        return ["none" if thresholds[sensor] is None else f"{thresholds[sensor]:.4f}" for sensor in ALARM_SENSORS]

    def next_to_others(split: str) -> str:
        return detection_table({"M2": m2[split], "M1": summary["m1"][split], **rules[split]})

    def by_limit(split: str) -> str:
        return detection_table({f"M2, at most {limit} per day": limits[limit][split] for limit in LIMITS})

    def better(h: int) -> int:
        return sum(r["m2"][h] < r["persistence"][h] for r in mae["validation"])

    def error_table(split: str, horizons: Iterable[int]) -> str:
        return table(["PLC", "Sensor", *(f"{h} ahead" for h in horizons)], [
            [r["plc_id"], f"`{r['sensor']}`", *(f"{r['m2'][h]:.4f} ({r['persistence'][h]:.4f})" for h in horizons)]
            for r in mae[split]])

    def where_persistence_is_better(split: str, horizons: Iterable[int]) -> str:
        worse = [(r, [str(h) for h in horizons if r["m2"][h] >= r["persistence"][h]]) for r in mae[split]]
        places = [f"`{r['sensor']}` at {r['plc_id']} ({', '.join(where)} ahead)" for r, where in worse if where]
        return f"M2 is not better than persistence for {', '.join(places)}." if places else (
            "M2 has the lower error for every sensor and horizon.")

    def next_to_plant(result: dict, sensor: str, digits: int) -> list[str]:
        return [f"{result[sensor][h]['m2']:.{digits}f} ({result[sensor][h]['plant']:.{digits}f})" for h in AFTER]

    def gaps(sensor: str) -> list[float]:
        """The largest difference to the plant after each number of windows."""
        return [max(abs(result[sensor][h]["m2"] - result[sensor][h]["plant"])
                    for results in physics.values() for result in results.values() if sensor in result) for h in AFTER]

    drawn_again = [[f"random state {r['random_state']}", *numbers(r["thresholds"]), *(
        cell for split in ("validation", "trial") for cell in (
            found(r[split]), f"{r[split]['false_alarms_per_day']:.1f}"))] for r in summary["resampled"]]
    return README.format(
        limit=LIMIT, m2=m2["validation"], spoofing=m2["validation"]["per_type"][SPOOFING],
        malicious={split: malicious(m2[split]) for split in FALSE_ALARMS}, trial=m2["trial"],
        trial_spoofing=m2["trial"]["per_type"][SPOOFING], days=len(days),
        rule_spoofing=max(r["per_type"][SPOOFING]["detected"] for r in rules["validation"].values()),
        longest={split: longest(split) for split in FALSE_ALARMS},
        shares={split: shares(split) for split in FALSE_ALARMS},
        rule_malicious={split: malicious(rules[split][SETPOINT]) for split in FALSE_ALARMS},
        m1_spoofing=summary["m1"]["validation"]["per_type"][SPOOFING]["detected"], m1_limit=m1.LIMIT,
        sensors=len(SENSORS), first=HORIZONS[0], last=HORIZONS[-1], better_first=better(HORIZONS[0]),
        better_last=better(HORIZONS[-1]), chlorine_gap=gaps(CHLORINE), outflow_gap=gaps(OUTFLOW), after=AFTER,
        mlflow_run=summary["mlflow_run_id"], experiment=EXPERIMENT, sources=source_lines(snapshots),
        validation=next_to_others("validation"), known_source=next_to_others("validation_known_source"),
        highest_limit=max(LIMITS),
        highest_spoofing=limits[max(LIMITS)]["validation"]["per_type"][SPOOFING]["detected"],
        max_flagged=MAX_FLAGGED, thresholds=table(
            ["False alarm limit", "Chlorine, PLC-2 (mg/L)", "Pressure, PLC-3 (bar)"],
            [[f"{limit} per day", *numbers(limits[limit]["thresholds"])] for limit in LIMITS]),
        limits_validation=by_limit("validation"), limits_known_source=by_limit("validation_known_source"),
        trial_table=next_to_others("trial"), day_false=span([day["false_alarms"] for day in days]),
        day_spoofing=span([day["spoofing"]["detected"] for day in days]), per_day=days[0]["spoofing"]["attacks"],
        spread=table(["Training days", "Threshold chlorine", "Threshold pressure", "Spoofing on `validation`",
                      "False alarms per day", "Spoofing on `trial`", "False alarms per day"],
                     [["as they are (the published model)", *numbers(summary["thresholds"]), *(
                         cell for split in ("validation", "trial") for cell in (
                             found(m2[split]), f"{m2[split]['false_alarms_per_day']:.1f}"))], *drawn_again]),
        errors_validation=error_table("validation", HORIZONS),
        persistence_validation=where_persistence_is_better("validation", HORIZONS),
        errors_sweep=error_table("sweep_validation", SWEEP_HORIZONS),
        persistence_sweep=where_persistence_is_better("sweep_validation", SWEEP_HORIZONS),
        doses=table(["Dose (g/h)", *(f"{pump}, after {h} windows" for pump in ("Running", "Stopped") for h in AFTER)],
                    [[dose, *next_to_plant(result, CHLORINE, 3),
                      *next_to_plant(physics["doses_intake_stopped"][dose], CHLORINE, 3)]
                     for dose, result in physics["doses"].items()]),
        safe_mode=table(["PLC in safe mode", *(f"Chlorine (mg/L) after {h} windows" for h in AFTER),
                         *(f"Outflow (L/s) after {h} windows" for h in AFTER)],
                        [[plc, *next_to_plant(result, CHLORINE, 3), *next_to_plant(result, OUTFLOW, 1)]
                         for plc, result in physics["safe_mode"].items()]),
        default_dose=DEFAULT_DOSE, high_dose=HIGH_DOSE,
        chart=f"![M2 scores over one day]({CHART})" if drawn else "No chart: matplotlib was not installed.",
        trees=PARAMETERS["max_iter"], windows=summary["parameters"]["training_pairs"], averaged=AVERAGED,
        ms=summary["scoring_time_ms"])


def main(argv=None) -> None:
    summary = run_training(argv, "python -m training.m2", "Train and measure M2.", EXPERIMENT,
                           lambda: train(load_snapshots(SNAPSHOTS, SPLITS), OUT))
    for split in MEASURED:
        r = summary["m2"][split]
        found = r["per_type"][SPOOFING]
        print(f"{split}: {found['detected']}/{found['attacks']} spoofing attacks, "
              f"{r['false_alarms_per_day']:.1f} false alarms per day")
    print(f"wrote {OUT / 'README.md'} and MLflow run {summary['mlflow_run_id']}")


if __name__ == "__main__":
    main()
