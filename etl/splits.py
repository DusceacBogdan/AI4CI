"""Build the named data splits of configs/splits.yaml from simulated runs (Milestone 2, section 5.2)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa

from common.reference import Strict, load_reference, read_yaml
from etl.snapshots import Snapshot, make_table, write_snapshot
from etl.sweep import run_sweep
from features.windows import build_rows
from simulator.config import load_config
from simulator.run import simulate

CONFIG = "configs/plant.yaml"
SPLITS = "configs/splits.yaml"
MAX_PROCESSES = 8


class Split(Strict):
    first_seed: int
    last_seed: int
    scenario: str
    sweep: bool = False  # step the setpoints and switch safe mode, as in etl/sweep.py


def load_splits(path=SPLITS) -> dict[str, Split]:
    return {name: Split.model_validate(value) for name, value in read_yaml(path).items()}


def simulate_run(split: Split, seed: int) -> tuple:
    """(run id, table, attacks) of one simulated run."""
    try:
        cfg = load_config(CONFIG, split.scenario, seed=seed)
        run, safe_mode = run_sweep(cfg) if split.sweep else (simulate(cfg), ())
    except ValueError as exc:  # attacks that cannot be placed
        raise ValueError(f"seed {seed}: {exc}") from None
    rows = build_rows(load_reference(CONFIG), (event for _, event in run.telemetry + run.modbus), safe_mode)
    return run.run_id, make_table(run.run_id, rows, run.attacks), run.attacks


def build_split(name: str, split: Split, out: Path) -> Snapshot:
    """Simulate every seed of the split and write the snapshot to the folder out/name."""
    seeds = range(split.first_seed, split.last_seed + 1)
    settings = load_config(CONFIG, split.scenario).model_dump(mode="json")
    del settings["seed"]  # the only setting that differs between the runs
    # Not a fork, the default of older Pythons on Linux: it can hang in a process that runs threads, as pyarrow does.
    with ProcessPoolExecutor(min(MAX_PROCESSES, len(seeds)), get_context("spawn")) as pool:
        runs = list(pool.map(simulate_run, [split] * len(seeds), seeds))
    tables = [table for _, table, _ in sorted(runs, key=lambda run: run[0])]
    return write_snapshot(
        out / name, pa.concat_tables(tables), [a for *_, attacks in runs for a in attacks],
        {"split": name, "seeds": list(seeds), "run_ids": [run_id for run_id, *_ in runs], "sweep": split.sweep,
         "config": settings})
