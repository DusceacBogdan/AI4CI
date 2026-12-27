"""Snapshots: labelled feature rows as Parquet files (Milestone 2, sections 5.1 and 5.2).

A snapshot is a folder with windows.parquet, attacks.jsonl and manifest.json.
Training and evaluation read only these folders. The manifest holds what is
needed to build the same rows again.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, NamedTuple, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common.reference import Reference
from common.schemas import AttackRecord
from features.windows import EPOCH, FEATURE_VERSION, WINDOW, FeatureBuilder, Row
from simulator.run import to_json

NORMAL = "normal"
SETTLE = timedelta(minutes=5)  # chlorine needs about this long after a malicious setpoint
WINDOWS, ATTACKS, MANIFEST = "windows.parquet", "attacks.jsonl", "manifest.json"
MAX_FOLDER_NAME = 255  # bytes, on the usual file systems

# Every feature of any PLC, in the order of features/windows.py. The names do not depend on the events.
FEATURES = tuple(dict.fromkeys(
    name for row in FeatureBuilder(Reference(assets=[])).window(EPOCH, ()) for name in row.features))
SCHEMA = pa.schema([
    ("run_id", pa.string()), ("window_start", pa.timestamp("us", tz="UTC")), ("plc_id", pa.string()),
    *((name, pa.float64()) for name in FEATURES),
    ("label", pa.string()), ("attack_id", pa.string()),
])


class Snapshot(NamedTuple):
    table: pa.Table
    attacks: list[AttackRecord]
    manifest: dict

    def column(self, name: str) -> np.ndarray:
        """One column as an array. A null is NaN in a feature and None in attack_id."""
        return self.table[name].to_numpy()


def attack_at(plc: str, start: datetime, attacks: Iterable[AttackRecord]) -> Optional[AttackRecord]:
    """The attack on this PLC that overlaps the window. Both ends of an attack belong to it."""
    # If a window holds the end of one attack and the start of the next, the earlier one gets it.
    return next((a for a in attacks if a.target_plc == plc and start <= a.end_ts and a.start_ts < start + WINDOW), None)


def make_table(run_id: str, rows: Iterable[Row], attacks: list[AttackRecord]) -> pa.Table:
    """The labelled rows of one run. attacks: those of the run, in time order."""
    records = []
    for row in sorted(rows, key=lambda row: (row.plc_id, row.start)):
        attack = attack_at(row.plc_id, row.start, attacks)
        records.append({
            "run_id": run_id, "window_start": row.start, "plc_id": row.plc_id, **row.features,
            "label": attack.attack_type.value if attack else NORMAL,
            "attack_id": attack.attack_id if attack else None,
        })
    return pa.Table.from_pylist(records, SCHEMA)


def attack_free(snapshot: Snapshot) -> np.ndarray:
    """True for the rows that show normal operation: label normal, and not within 5 minutes after an attack."""
    free = snapshot.column("label") == NORMAL
    runs, plcs, starts = (snapshot.column(name) for name in ("run_id", "plc_id", "window_start"))
    for a in snapshot.attacks:
        end = np.datetime64(a.end_ts.replace(tzinfo=None))
        settling = (starts > end) & (starts <= end + np.timedelta64(SETTLE))
        free &= ~((runs == a.run_id) & (plcs == a.target_plc) & settling)
    return free


def git_state() -> dict:
    """The commit of this code, and whether tracked or untracked files differ from it. Both null without git."""
    def git(*args) -> str:
        return subprocess.run(["git", *args], cwd=Path(__file__).parent, check=True,
                              capture_output=True, text=True).stdout

    try:
        return {"git_commit": git("rev-parse", "HEAD").strip(), "git_dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def check_folder_name(run_id: str) -> None:
    """A stored run gets a snapshot folder with the name of its run id. Raises ValueError if that is impossible."""
    if "/" in run_id or run_id in (".", "..") or len(run_id.encode()) > MAX_FOLDER_NAME:
        raise ValueError(f"run id {run_id} cannot be the name of a folder")


def read_manifest(folder: Path) -> dict:
    """Raises ValueError if the folder has no manifest of a snapshot."""
    try:
        manifest = json.loads((folder / MANIFEST).read_bytes())
    except (OSError, ValueError):
        manifest = None
    if not isinstance(manifest, dict) or "feature_version" not in manifest:
        raise ValueError(f"{folder / MANIFEST} is missing or is not the manifest of a snapshot")
    return manifest


def check_replaceable(folder: Path, source: dict) -> None:
    """Raises ValueError unless the folder is a snapshot with the same source and holds nothing else."""
    old = read_manifest(folder)
    if other := {path.name for path in folder.iterdir()} - {WINDOWS, ATTACKS, MANIFEST}:
        raise ValueError(f"{folder} is not replaced, because it also holds {', '.join(sorted(other))}")
    # Run ids count too: on macOS, two ids that differ only in case name the same folder.
    same_run = "split" in source or old.get("run_ids") == source["run_ids"]
    if old.get("split") != source.get("split") or not same_run:
        raise ValueError(f"{folder} is not replaced, because it holds the snapshot of "
                         f"{old.get('split') or old.get('run_ids')}")


def write_snapshot(folder: Path, table: pa.Table, attacks: Iterable[AttackRecord], source: dict) -> Snapshot:
    """Write a snapshot in one step, in place of an older one with the same source. source goes into the manifest."""
    attacks = sorted(attacks, key=lambda a: (a.run_id, a.start_ts))
    manifest = {
        **source, "feature_version": FEATURE_VERSION, "rows": table.num_rows,
        "rows_per_label": dict(sorted(Counter(table["label"].to_pylist()).items())), **git_state(),
    }
    if folder.exists():
        check_replaceable(folder, source)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".building-") as temporary:
        new, old = Path(temporary) / "new", Path(temporary) / "old"
        new.mkdir()
        pq.write_table(table, new / WINDOWS)
        (new / ATTACKS).write_text("".join(to_json(a) + "\n" for a in attacks), encoding="utf-8", newline="\n")
        (new / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        try:
            if folder.exists():
                folder.rename(old)  # removed with the temporary folder
            new.rename(folder)
        except BaseException:  # also Ctrl-C
            if old.exists() and not folder.exists():
                old.rename(folder)
            raise
    return Snapshot(table, attacks, manifest)


def read_json_lines(path: Path, model) -> list:
    """One object of the pydantic model per line. Raises OSError, and ValueError with the line that is wrong."""
    records = []
    for number, line in enumerate(path.read_bytes().splitlines(), 1):
        try:
            records.append(model.model_validate_json(line))
        except ValueError:
            raise ValueError(f"{path}, line {number} is not a valid {model.__name__}") from None
    return records


def load_snapshot(folder: Path) -> Snapshot:
    """Raises ValueError with the file name if a part is missing or damaged, or if this code has other features."""
    folder = Path(folder)
    manifest = read_manifest(folder)
    if manifest["feature_version"] != FEATURE_VERSION:
        raise ValueError(f"{folder} has feature version {manifest['feature_version']}, this code needs "
                         f"{FEATURE_VERSION}")
    try:
        table = pq.read_table(folder / WINDOWS)
    except (OSError, pa.ArrowException):
        table = None
    if table is None or table.schema != SCHEMA:
        raise ValueError(f"{folder / WINDOWS} is missing or damaged")
    try:
        attacks = read_json_lines(folder / ATTACKS, AttackRecord)
    except OSError:
        attacks = None
    if attacks is None or set(table["attack_id"].unique().to_pylist()) - {None, *(a.attack_id for a in attacks)}:
        raise ValueError(f"{folder / ATTACKS} is missing or incomplete")
    return Snapshot(table, attacks, manifest)
