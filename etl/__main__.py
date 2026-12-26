"""Command line: python -m etl split NAME ... | run RUN_ID | replay (--dir DIR | --run-id ID) --redis URL --as NEW_ID

run and replay --run-id need the variables POSTGRES_DB and ETL_DB_PASSWORD of .env. See the README.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import psycopg
import redis
import yaml

from common.schemas import AttackRecord
from etl.replay import read_files, replay
from etl.snapshots import ATTACKS, NORMAL, check_folder_name, read_json_lines
from etl.splits import SPLITS, build_split, load_splits
from etl.stored_runs import build_run, read_run
from ingestion.validator import MAX_RUN_ID


def main(argv=None) -> None:
    try:
        run(argv)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)


def run(argv) -> None:
    parser = argparse.ArgumentParser(prog="python -m etl", description="Offline ETL: snapshots and replay.")
    commands = parser.add_subparsers(dest="command", required=True)
    out = argparse.ArgumentParser(add_help=False)
    out.add_argument("--out", type=Path, default=Path("data/snapshots"), help="parent folder of the snapshots")
    split = commands.add_parser("split", parents=[out], help="simulate the runs of named splits and build snapshots")
    split.add_argument("names", nargs="+", metavar="NAME", help=f"a split of {SPLITS}")
    stored = commands.add_parser("run", parents=[out], help="build a snapshot from a run stored in TimescaleDB")
    stored.add_argument("run_id", metavar="RUN_ID")
    again = commands.add_parser("replay", help="publish recorded events again to both Redis streams")
    source = again.add_mutually_exclusive_group(required=True)
    source.add_argument("--dir", type=Path, help="folder with telemetry.jsonl and modbus.jsonl")
    source.add_argument("--run-id", help="a run stored in TimescaleDB")
    again.add_argument("--redis", required=True, help="Redis URL, e.g. redis://localhost:6379/0")
    again.add_argument("--as", dest="new_id", required=True, metavar="NEW_RUN_ID", help="run id of the replayed events")
    again.add_argument("--speed", type=float, default=1.0,
                       help="simulated seconds per wall second; 0 = as fast as possible")
    args = parser.parse_args(argv)
    try:
        {"split": run_split, "run": run_stored, "replay": run_replay}[args.command](args)
    except psycopg.Error as exc:
        message = f"the database failed: {exc}"
    except redis.RedisError as exc:
        message = f"Redis failed: {exc}"
    except (OSError, ValueError, yaml.YAMLError) as exc:
        message = str(exc)
    else:
        return
    parser.exit(2, f"error: {' '.join(message.split())}\n")


def run_split(args) -> None:
    splits = load_splits()
    if unknown := [name for name in args.names if name not in splits]:
        raise ValueError(f"no split {', '.join(unknown)} in {SPLITS}, it has {', '.join(splits)}")
    for name in args.names:
        begin = time.monotonic()
        manifest = build_split(name, splits[name], args.out).manifest
        print(f"{args.out / name}: {len(manifest['seeds'])} runs, {manifest['rows']} rows "
              f"({labels(manifest)}) in {time.monotonic() - begin:.0f} s")


def run_stored(args) -> None:
    manifest = build_run(args.run_id, args.out).manifest
    print(f"{args.out / args.run_id}: {manifest['rows']} rows ({labels(manifest)})")
    if not (manifest["attacks_outside_the_events"] or set(manifest["rows_per_label"]) - {NORMAL}):
        print("the attack registry has no attack of this run, so every row is labelled normal")
    if outside := manifest["attacks_outside_the_events"]:
        print(f"{outside} attacks lie outside the stored events and are left out")
    c = manifest["online_vs_offline"]
    print(f"online and offline features: {c['values_that_differ']} of {c['values_compared']} values differ, "
          f"in {c['rows_that_differ']} of {c['rows_compared']} rows; "
          f"{c['rows_only_online']} rows only online, {c['rows_only_offline']} only offline")
    for name, rows in c["rows_that_differ_per_feature"].items():
        print(f"  {name}: {rows} rows differ")


def run_replay(args) -> None:
    if not (0 < len(args.new_id) <= MAX_RUN_ID and args.new_id.isprintable()):
        raise ValueError(f"the new run id must be 1 to {MAX_RUN_ID} printable characters")
    check_folder_name(args.new_id)  # else "etl run" could not build its snapshot
    old_ids = {args.run_id}
    if args.dir and (args.dir / ATTACKS).exists():  # the event files do not hold the run id, the labels do
        old_ids = {a.run_id for a in read_json_lines(args.dir / ATTACKS, AttackRecord)}
    if args.new_id in old_ids:
        raise ValueError(f"{args.new_id} is the run id of the recorded events. Ingestion would drop them as duplicates")
    try:
        client = redis.Redis.from_url(args.redis)
        client.ping()
    except (redis.RedisError, ValueError, TypeError) as exc:  # TypeError: an unknown option in the URL
        # The message may quote the URL, so only name the error.
        raise ValueError(f"cannot reach Redis: {type(exc).__name__}") from None
    with client:
        events = read_files(args.dir) if args.dir else read_run(args.run_id).events
        counts = replay(events, client, args.new_id, args.speed)
    print(f"run {args.new_id}: " + " and ".join(f"{n} {stream}" for stream, n in counts.items()) + " events published")


def labels(manifest: dict) -> str:
    return ", ".join(f"{n} {label}" for label, n in manifest["rows_per_label"].items())


if __name__ == "__main__":
    main()
