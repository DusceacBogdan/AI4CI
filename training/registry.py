"""Registers trained models and promotes them: python -m training.registry (Milestone 2, section 5.3)

register takes the published models, those of docs/results/. A model that beats the champion on the validation runs
becomes the challenger. promote makes the challenger the champion, after a check on the test set by hand.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from models.registry import CHALLENGER, CHAMPION, NAMES, PREFIX, aliases, fetch, mlflow_session, run_of

RESULTS = Path("docs/results")
# What decides on the validation runs, the most important first: name -> metrics of the MLflow run to add up, and
# whether more is better.
CRITERIA = {
    "m1": {"attacks detected": (("validation_detected", "validation_known_source_detected"), True),
           "false alarms": (("validation_false_alarms", "validation_known_source_false_alarms"), False)},
    "m2": {"recall of spoofing": (("validation_recall_sensor_spoofing",), True),
           "false alarms": (("validation_false_alarms",), False)},
    "m3": {"macro F1": (("validation_macro_f1",), True)},
}
TAG = "promotion_reason"


def beats(name: str, new: dict[str, float], old: dict[str, float]) -> bool:
    """Strictly better in the first criterion in which the two differ. new, old: results of validation()."""
    for criterion, (_, more_is_better) in CRITERIA[name].items():
        if new[criterion] != old[criterion]:
            return (new[criterion] > old[criterion]) == more_is_better
    return False


def validation(name: str, run) -> dict[str, float]:
    """Criterion -> result of this run."""
    try:
        return {criterion: sum(run.data.metrics[metric] for metric in metrics)
                for criterion, (metrics, _) in CRITERIA[name].items()}
    except KeyError as exc:
        raise ValueError(f"{name}: run {run.info.run_id} has no metric {exc}") from None


def validation_days(run) -> dict[str, str]:
    """Validation split -> its seeds, as the training logged them."""
    return {name: seeds for name, seeds in sorted(run.data.params.items())
            if name.startswith("validation") and name.endswith("_seeds")}


def register(client, name: str, run_id: str) -> str:
    """Make the model of this run the challenger if it beats the champion. Returns what happened."""
    from mlflow.exceptions import MlflowException

    try:
        run = client.get_run(run_id)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        raise ValueError(f"{name}: this MLflow has no run {run_id}. "
                         f"Train the model here first with python -m training.{name}") from None
    if run.info.status != "FINISHED" or run.info.lifecycle_stage != "active":
        raise ValueError(f"{name}: run {run_id} is not finished or was deleted")
    fetch(client, name, run_id)  # do not register what the server would refuse
    results = validation(name, run)

    # An earlier call can have ended before it set the alias.
    version = next((v.version for v in client.search_model_versions(f"name='{PREFIX + name}'")
                    if v.run_id == run_id), None)
    champion = aliases(client, name).get(CHAMPION)
    if champion is not None:
        if version is not None and int(version) == champion:
            return f"{name}: version {champion} of this run is the champion already"
        champion_run = client.get_run(run_of(client, name, champion))
        # ponytail: the seeds only. A simulator that gives other days for the same seeds is not noticed.
        if (days := validation_days(run)) != (others := validation_days(champion_run)):
            raise ValueError(f"{name}: measured on the days {days}, but the champion on {others}. "
                             "Train both on the same validation runs")
        old = validation(name, champion_run)
        if not beats(name, results, old):
            return f"{name}: not registered, {results} does not beat {old} of the champion, version {champion}"
    if version is None:
        try:
            client.create_registered_model(PREFIX + name)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        version = client.create_model_version(PREFIX + name, f"runs:/{run_id}/model", run_id,
                                              await_creation_for=0).version
    client.set_registered_model_alias(PREFIX + name, CHALLENGER, version)
    return f"{name}: version {version} is the challenger, {results}"


def promote(client, names: Iterable[str], reason: str) -> dict[str, int]:
    """Make the challengers of these models the champions, or change nothing if one cannot be. Returns the versions."""
    versions = {}
    for name in names:
        if (version := aliases(client, name).get(CHALLENGER)) is None:
            raise ValueError(f"{name} has no challenger")
        fetch(client, name, run_of(client, name, version))
        versions[name] = version
    for name, version in versions.items():
        client.set_model_version_tag(PREFIX + name, str(version), TAG, reason)
        client.set_registered_model_alias(PREFIX + name, CHAMPION, str(version))
        client.delete_registered_model_alias(PREFIX + name, CHALLENGER)
    return versions


def published_run(name: str) -> str:
    """The MLflow run of the model in docs/results/."""
    path = RESULTS / name / "summary.json"
    try:
        return json.loads(path.read_bytes())["mlflow_run_id"]
    except (OSError, ValueError, KeyError):
        raise ValueError(f"{path} is missing or names no MLflow run") from None


def model(name: str) -> str:
    """Not choices= of argparse: Python 3.11 then refuses a command without names."""
    if name not in NAMES:
        raise argparse.ArgumentTypeError(f"no model {name}, only {', '.join(NAMES)}")
    return name


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training.registry", description="Register and promote models.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("register", help="make published models challengers if they beat the champions")
    command.add_argument("names", nargs="*", type=model, metavar="MODEL", help="m1, m2, m3 (default: all)")
    command = commands.add_parser("promote", help="make challengers the champions")
    command.add_argument("names", nargs="+", type=model, metavar="MODEL", help="m1, m2, m3")
    command.add_argument("--reason", required=True, help="the check on the test set that this rests on")
    args = parser.parse_args(argv)
    if args.command == "promote" and not args.reason.strip():
        parser.error("--reason must not be empty")
    with mlflow_session(parser):
        from mlflow import MlflowClient

        client = MlflowClient()
        if args.command == "register":
            for name in args.names or NAMES:
                print(register(client, name, published_run(name)))
        else:
            for name, version in promote(client, args.names, args.reason).items():
                print(f"{name}: version {version} is the champion")


if __name__ == "__main__":
    main()
