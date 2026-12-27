"""What the training commands share: the start of MLflow, one-line errors, and how a run is logged and published."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Callable


def run_training(argv, prog: str, description: str, experiment: str, train: Callable[[], dict]) -> dict:
    """The result of train(), which runs with this MLflow experiment. An error ends the program with one line."""
    parser = argparse.ArgumentParser(prog=prog, description=description)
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
        mlflow.set_experiment(experiment)
        return train()
    except KeyboardInterrupt:
        parser.exit(130, "interrupted\n")
    except (MlflowException, RequestException):  # the message may quote the address, so do not print it
        parser.exit(2, "error: MLflow does not answer or refused the request. "
                       "Start it with docker compose up -d mlflow, or set MLFLOW_TRACKING_URI\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {' '.join(str(exc).split())}\n")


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
