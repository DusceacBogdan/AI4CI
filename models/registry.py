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

from models import load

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


def fetch(client, name: str, run_id: str) -> dict:
    """The model that this run logged. Raises ValueError if this code cannot use it."""
    with tempfile.TemporaryDirectory() as folder:
        path = client.download_artifacts(run_id, f"model/{name}.joblib", folder)
        try:
            return load(Path(path))
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc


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
