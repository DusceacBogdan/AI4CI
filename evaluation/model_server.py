"""Compares a running model server with direct calls and measures it: python -m evaluation.model_server

Reads the snapshot validation and the champions of the model registry, and writes docs/results/model-server/.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
import pyarrow as pa
import requests

from etl.snapshots import NORMAL, git_state, load_snapshot
from evaluation.baselines import SNAPSHOTS, table, write_results
from features.windows import FEATURE_VERSION
from models import m1, m2, m3
from models.m2 import PLCS, SENSOR_COLUMNS
from models.registry import Champions, champions, mlflow_session
from models.server import EMPTY, M2_NEEDED

SPLIT = "validation"
EVERY = 20  # one of so many windows, next to the first ones of each run and all windows with an attack
TOLERANCE = 1e-9
TARGET_MS = 100
OUT = Path("docs/results/model-server")
NEEDED = {"score": M2_NEEDED, "classify": m3.NEEDED}  # windows per endpoint

README = """# Model server

Written by `python -m evaluation.model_server`. All numbers are in [summary.json](summary.json).

{windows} windows of `{split}` were sent to a running server, one request after the other, with the rows of the latest {score_needed} windows for `/score` and {classify_needed} for `/classify`. {attack} of them hold an attack, {start} are among the first {classify_needed} of a run, and the intake pump runs in {pump_on} and stands still in {pump_off}. Champions: {versions}.

**Same answers.** The largest difference to a direct call of the model code on the whole split is {difference:.1g}. Up to {tolerance:g} counts as equal.

**Latency.** Time of a request over HTTP on one machine, as the caller sees it, with the JSON on both sides:

{latency}

The longest `/score` is {verdict} the {target} ms per window that the plan allows for the trigger. The time to read the rows from the database is not included.
"""


def body(rows: list[list[dict]], from_run_start: bool) -> dict:
    """The request for the last of these windows. rows: the rows of each window, as in a snapshot."""
    return {"feature_version": FEATURE_VERSION, "from_run_start": from_run_start, "rows": [
        {"window_start": row["window_start"].isoformat(), "plc_id": row["plc_id"],
         "features": {name: row[name] for name in EMPTY[row["plc_id"]]}} for window in rows for row in window]}


def expected(models: Champions, rows: pa.Table) -> dict[str, np.ndarray]:
    """The answers of direct calls on all rows at once: endpoint -> one line per row."""
    residuals = m2.score(models.artifacts["m2"], rows)
    return {"score": np.column_stack([m1.score(models.artifacts["m1"], rows), residuals]),
            "classify": m3.predict_proba(models.artifacts["m3"], rows, residuals)}


def received(endpoint: str, answer: dict) -> np.ndarray:
    """An answer in the form of expected(), one line per PLC."""
    if endpoint == "classify":
        return np.array([[answer["probabilities"][plc][name] for name in m3.CLASSES] for plc in PLCS])
    residuals = [[answer["m2_residuals"][sensor] if of == plc else None for sensor, (of, _) in SENSOR_COLUMNS.items()]
                 for plc in PLCS]
    return np.column_stack([[answer["m1_scores"][plc] for plc in PLCS], np.array(residuals, dtype=float)])


def compare(url: str, models: Champions, rows: pa.Table) -> dict:
    """Send the chosen windows of a snapshot. Raises ValueError on the first answer that is not that of a direct call."""
    rows = rows.sort_by([(name, "ascending") for name in ("run_id", "window_start", "plc_id")])
    direct, records = expected(models, rows), rows.to_pylist()
    times, difference = {endpoint: [] for endpoint in NEEDED}, 0.0
    counts = dict.fromkeys(("windows", "attack", "start", "pump_on", "pump_off"), 0)
    latest, position, run = deque(maxlen=m3.NEEDED), 0, None
    with requests.Session() as session:
        for i in range(0, len(records), len(PLCS)):
            window = records[i:i + len(PLCS)]
            if window[0]["run_id"] != run:
                run, position = window[0]["run_id"], 0
                latest.clear()
            latest.append(window)
            position += 1
            attack, start = any(row["label"] != NORMAL for row in window), position <= m3.NEEDED
            if not (attack or start or position % EVERY == 0):
                continue
            for endpoint, needed in NEEDED.items():
                begin = time.perf_counter()
                response = session.post(f"{url}/{endpoint}", timeout=10, json=body(
                    list(latest)[-needed:], from_run_start=position < needed))
                times[endpoint].append((time.perf_counter() - begin) * 1000)
                if response.status_code != 200:
                    raise ValueError(f"/{endpoint} answered with status {response.status_code}")
                answer = response.json()
                if any(models.versions[name] != version for name, version in answer["model_versions"].items()):
                    raise ValueError("the server uses other versions than the champions. Call /reload first")
                got, want = received(endpoint, answer), direct[endpoint][i:i + len(PLCS)]
                if not np.allclose(got, want, rtol=0, atol=TOLERANCE, equal_nan=True):
                    raise ValueError(f"/{endpoint} differs from a direct call at {window[0]['window_start']} of {run}")
                difference = max(difference, np.nanmax(np.abs(got - want)))
            counts["windows"] += 1
            counts["attack"] += attack
            counts["start"] += start
            counts["pump_on" if window[0]["pump_on_last"] else "pump_off"] += 1
    return {**counts, "largest_difference": float(difference), "latency_ms": {endpoint: {
        "median": float(np.median(ms)), "p99": float(np.quantile(ms, 0.99)), "max": max(ms)}
        for endpoint, ms in times.items()}}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation.model_server", description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8020", help="address of the running model server")
    args = parser.parse_args(argv)
    with mlflow_session(parser):
        from mlflow import MlflowClient

        models, snapshot = champions(MlflowClient()), load_snapshot(SNAPSHOTS / SPLIT)
        try:
            result = compare(args.url, models, snapshot.table)
        except requests.RequestException as exc:
            raise ValueError(f"no answer from the model server ({type(exc).__name__}). "
                             "Start it with python -m models") from None
    summary = {"split": SPLIT, "model_versions": models.versions, **git_state(), **result}
    latency = result["latency_ms"]
    write_results(OUT, summary, README.format(
        **result, split=SPLIT, score_needed=M2_NEEDED, classify_needed=m3.NEEDED, tolerance=TOLERANCE,
        difference=result["largest_difference"], target=TARGET_MS,
        verdict="within" if latency["score"]["max"] < TARGET_MS else "above",
        versions=", ".join(f"{name.upper()} version {version}" for name, version in models.versions.items()),
        latency=table(["Endpoint", "Median (ms)", "99% are below (ms)", "Longest (ms)"],
                      [[f"`/{endpoint}`", *(f"{value:.1f}" for value in ms.values())] for endpoint, ms in latency.items()])))
    print(f"{result['windows']} windows, largest difference {result['largest_difference']:.1g}, longest /score "
          f"{latency['score']['max']:.1f} ms, wrote {OUT / 'README.md'}")


if __name__ == "__main__":
    main()
