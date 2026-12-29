"""What the training commands share: how a run starts, and how it is logged and published."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Callable

from models.registry import mlflow_session


def run_training(argv, prog: str, description: str, experiment: str, train: Callable[[], dict]) -> dict:
    """The result of train(), which runs with this MLflow experiment. An error ends the program with one line."""
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.parse_args(argv)
    with mlflow_session(parser):
        import mlflow

        mlflow.set_experiment(experiment)
        return train()


def publish(model: Path, results: Path, out: Path, chart: str, parameters: dict, metrics: dict[str, float],
            snapshots: dict[str, dict]) -> None:
    """Log everything to the active MLflow run and then copy the folder results over out.

    snapshots: the result of evaluation.baselines.sources().
    """
    import mlflow

    mlflow.log_params({**parameters, **{f"{name}_{key}": str(s[key]) for name, s in snapshots.items()
                                        for key in ("seeds", "git_commit", "git_dirty")}})
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(str(model), "model")
    mlflow.log_artifacts(str(results), "results")
    # Only now, so that a failed run leaves the old results complete.
    (out / chart).unlink(missing_ok=True)  # without matplotlib there is no new one
    shutil.copytree(results, out, dirs_exist_ok=True)
