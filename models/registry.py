"""The model registry in MLflow: its address, its errors and the champions (Milestone 2, section 5.3).

A champion is the version of a model that is in use. training/registry.py registers and promotes versions.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa

from features.windows import EPOCH
from models import EMPTY, SCHEMA, load, m1, m2, m3

NAMES = ("m1", "m2", "m3")
CHAMPION, CHALLENGER = "champion", "challenger"
PREFIX = ""  # of the names in the registry. Only the test with the real MLflow sets another one


@contextmanager
def mlflow_session(parser: argparse.ArgumentParser):
    """Use the MLflow of the environment. An error in the block ends the program with one line."""
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI"):
        if "@" in os.environ.get(name, ""):  # MLflow prints the address, also when all goes well
            parser.exit(2, f"error: {name} must not hold a user or password. "
                           "Set MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD instead\n")
    # Without these, MLflow repeats a failed request for minutes.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")  # seconds

    try:
        import mlflow  # here, because it takes a second and only the commands that call this need it
        from mlflow.exceptions import MlflowException

        if not os.environ.get("MLFLOW_TRACKING_URI"):
            mlflow.set_tracking_uri(f"http://localhost:{os.environ.get('MLFLOW_PORT', '5001')}")
        yield
    except KeyboardInterrupt:
        parser.exit(130, "interrupted\n")
    except (MlflowException, OSError, ValueError) as exc:
        parser.exit(2, f"error: {explain(exc)}\n")


def explain(exc: Exception) -> str:
    """One line about an error of the session."""
    from mlflow.exceptions import MlflowException
    from requests import RequestException

    if isinstance(exc, (MlflowException, RequestException)):  # the message may quote the address, so leave it out
        return ("MLflow does not answer or refused the request. "
                "Start it with docker compose up -d mlflow, or set MLFLOW_TRACKING_URI")
    return " ".join(str(exc).split())


def aliases(client, name: str) -> dict[str, int]:
    """Alias -> version of a model. Empty if the model is not registered."""
    from mlflow.exceptions import MlflowException

    # Not search_registered_models(): with client 2.22 and server 2.19 it finds nothing and raises no error.
    try:
        found = client.get_registered_model(PREFIX + name).aliases
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return {}
    return {alias: int(version) for alias, version in found.items()}


def run_of(client, name: str, version: int) -> str:
    """The training run that made this version."""
    return client.get_model_version(PREFIX + name, str(version)).run_id


def try_out(name: str, artifact: dict) -> None:
    """Use everything that the server needs of a model, on one empty window. Raises any error if a part is missing."""
    rows = pa.Table.from_pylist([{"run_id": "", "window_start": EPOCH, "plc_id": plc, **features}
                                 for plc, features in EMPTY.items()], SCHEMA)
    if name == "m1":
        m1.score(artifact, rows) >= artifact["threshold"]
    elif name == "m2":
        m2.predict(artifact, *(np.ones((1, len(columns))) for columns in (m2.STATE, m2.SETTINGS, m2.SETTINGS)))
        m2.flag(m2.score(artifact, rows), artifact["thresholds"])
    else:
        m3.predict(artifact, rows, np.full((len(EMPTY), len(m2.SENSORS)), np.nan))


def fetch(client, name: str, run_id: str) -> dict:
    """The model that this run logged. Raises ValueError if this code cannot use it."""
    file = f"model/{name}.joblib"
    if file not in [found.path for found in client.list_artifacts(run_id, "model")]:
        raise ValueError(f"{name}: run {run_id} has no file {file}")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(client.download_artifacts(run_id, file, folder))
        try:
            artifact = load(path)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    try:
        try_out(name, artifact)
    except Exception as exc:  # whatever is wrong with it, it must not replace a model that works
        raise ValueError(f"{name}: the model of run {run_id} gives no score ({type(exc).__name__})") from exc
    return artifact


class Champions(NamedTuple):
    versions: dict[str, int]
    artifacts: dict[str, dict]


def champions(client) -> Champions:
    """The champion of every model. Raises ValueError if one is missing or this code cannot use it."""
    versions, artifacts = {}, {}
    for name in NAMES:
        if (version := aliases(client, name).get(CHAMPION)) is None:
            raise ValueError(f"{name} has no champion in the model registry. "
                             "Register and promote one with python -m training.registry")
        versions[name], artifacts[name] = version, fetch(client, name, run_of(client, name, version))
    return Champions(versions, artifacts)
