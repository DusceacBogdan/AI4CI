"""Read a run that ingestion stored in TimescaleDB, and compare its online features with recomputed ones.

It connects as etl_role, the only application role that can read the labels,
and never writes.
"""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

from psycopg.rows import dict_row

from common.reference import load_reference
from common.schemas import AttackRecord
from etl.snapshots import Snapshot, check_folder_name, make_table, write_snapshot
from etl.splits import CONFIG
from features.windows import FEATURE_VERSION, WINDOW, Event, Row, build_rows
from ingestion.storage import COLUMNS, TABLES, connect
from ingestion.validator import MODELS

MISSING = object()  # a feature that a row does not have. None is a value: no reading so far


class StoredRun(NamedTuple):
    events: list[Event]  # late ones too
    online: list[Row]
    online_versions: set[int]  # feature versions of the online rows
    attacks: list[AttackRecord]  # in time order


def read_run(run_id: str) -> StoredRun:
    """Raises psycopg.Error, and ValueError for an unknown run id or a missing variable."""
    try:
        conn = connect("etl_role", "ETL_DB_PASSWORD")
    except KeyError as exc:
        raise ValueError(f"an environment variable is not set: {exc}") from None
    with closing(conn), conn.transaction():
        # One consistent view, even while ingestion goes on.
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        cursor = conn.cursor(row_factory=dict_row)

        def select(columns, table, order, condition="true") -> list[dict]:
            return cursor.execute(
                f"SELECT {', '.join(columns)} FROM {table} WHERE run_id = %s AND {condition} ORDER BY {order}",
                (run_id,)).fetchall()

        events = [MODELS[stream].model_validate(row)
                  for stream, table in TABLES.items() for row in select(COLUMNS[stream], table, "ts")]
        if not events:
            raise ValueError(f"no events of run {run_id} in the database")
        online = select(("window_start", "plc_id", "features", "feature_version"), "window_features", "window_start",
                        "computed_online")
        attacks = [AttackRecord.model_validate(row)
                   for row in select(AttackRecord.model_fields, "ground_truth.attack_registry", "start_ts")]
    return StoredRun(events, [Row(row["window_start"], row["plc_id"], row["features"]) for row in online],
                     {row["feature_version"] for row in online}, attacks)


def compare(online: list[Row], offline: list[Row]) -> dict:
    """How far the online rows are from the offline rows (section 6.3). A row is one window of one PLC."""
    on, off = ({(row.start, row.plc_id): row.features for row in rows} for rows in (online, offline))
    both = on.keys() & off.keys()
    differ = Counter()  # feature -> rows
    rows = values = 0
    for key in both:
        names = on[key].keys() | off[key].keys()
        different = [name for name in names if on[key].get(name, MISSING) != off[key].get(name, MISSING)]
        values += len(names)
        rows += bool(different)
        differ.update(different)
    return {
        "rows_compared": len(both), "rows_that_differ": rows,
        "values_compared": values, "values_that_differ": differ.total(),
        "rows_that_differ_per_feature": dict(sorted(differ.items())),
        "rows_only_online": len(on.keys() - off.keys()), "rows_only_offline": len(off.keys() - on.keys()),
    }


def build_run(run_id: str, out: Path) -> Snapshot:
    """Write the snapshot of a stored run to the folder out/run_id."""
    check_folder_name(run_id)
    run = read_run(run_id)
    if other := run.online_versions - {FEATURE_VERSION}:
        raise ValueError(f"the online features of run {run_id} have version {min(other)}, this code has "
                         f"{FEATURE_VERSION}, so they cannot be compared")
    rows = build_rows(load_reference(CONFIG), run.events)
    begin, end = rows[0].start, rows[-1].start + WINDOW
    # The simulator stores all labels before a run starts. After an interrupted run some lie past its last event.
    attacks = [a for a in run.attacks if a.start_ts < end and a.end_ts >= begin]
    return write_snapshot(out / run_id, make_table(run_id, rows, attacks), attacks, {
        "run_ids": [run_id], "attacks_outside_the_events": len(run.attacks) - len(attacks),
        "online_vs_offline": compare(run.online, rows)})
