"""Write attack labels to ground_truth.attack_registry (Milestone 2, section 2.6).

Only the simulator writes here, with the admin credentials from the
environment (the POSTGRES_* and TIMESCALE_PORT variables of .env). Online
services connect as app_role, which cannot read this schema.

All labels of a run are stored before it starts, because the plan is fixed by
the settings. So after an interrupted run, labels can lie later than its last
event. Both ends of a label are inclusive: a malicious setpoint is restored
exactly at end_ts.
"""

from __future__ import annotations

import os
from typing import Iterable

import psycopg
from psycopg.types.json import Jsonb

from common.schemas import AttackRecord


def store_labels(run_id: str, records: Iterable[AttackRecord]) -> None:
    """Replace all labels of this run id, in one transaction.

    Raises KeyError for a missing variable and psycopg.Error when the database
    does not accept the labels; then the old ones stay.
    """
    with psycopg.connect(
        host=os.environ.get("TIMESCALE_HOST", "localhost"), port=os.environ.get("TIMESCALE_PORT", "5432"),
        dbname=os.environ["POSTGRES_DB"], user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"], connect_timeout=5,
    ) as conn:
        conn.execute("DELETE FROM ground_truth.attack_registry WHERE run_id = %s", (run_id,))
        for r in records:
            conn.execute(
                "INSERT INTO ground_truth.attack_registry"
                " (attack_id, run_id, attack_type, start_ts, end_ts, target_plc, src_ip, parameters)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (r.attack_id, r.run_id, r.attack_type.value, r.start_ts, r.end_ts, r.target_plc, r.src_ip,
                 Jsonb(r.parameters)),
            )
