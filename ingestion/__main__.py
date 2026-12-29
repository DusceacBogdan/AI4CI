"""Command line: python -m ingestion --redis redis://localhost:6379/0 [--drain]

Needs the variables POSTGRES_DB and APP_DB_PASSWORD of .env. See the README.
"""

from __future__ import annotations

import argparse
import signal
import sys
from contextlib import closing

import psycopg
import redis
import yaml
from pydantic import ValidationError
from redis.backoff import NoBackoff
from redis.retry import Retry

from common.reference import load_reference
from ingestion.pipeline import Pipeline
from ingestion.storage import Database

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


def main(argv=None) -> None:
    try:
        run(argv)
    except KeyboardInterrupt:  # during the start; later see run_until_stopped()
        print("interrupted", file=sys.stderr)
        sys.exit(130)


def run(argv) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ingestion", description="Validate, store and window the events of both Redis streams.")
    parser.add_argument("--redis", required=True, help="Redis URL, e.g. redis://localhost:6379/0")
    parser.add_argument("--config", default="configs/plant.yaml",
                        help="YAML file with the asset inventory and the maintenance schedule")
    parser.add_argument("--drain", action="store_true",
                        help="process what is in the streams, close all windows and exit; "
                             "without it, run until Ctrl-C")
    args = parser.parse_args(argv)

    def fail(message: str, exc: Exception) -> None:
        parser.exit(2, f"error: {message}: {' '.join(str(exc).split())}\n")

    try:
        reference = load_reference(args.config)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'config'}: {e['msg']}" for e in exc.errors())
        parser.exit(2, f"error: invalid config {args.config}: {problems}\n")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        fail(f"cannot read config {args.config}", exc)

    try:
        # No retries: a repeated XREADGROUP would skip the entries of a reply that got lost.
        client = redis.Redis.from_url(args.redis, retry=Retry(NoBackoff(), 0))
        client.ping()
    except (redis.RedisError, ValueError, TypeError) as exc:  # TypeError: an unknown option in the URL
        # The message may quote the URL, so only name the error.
        parser.exit(2, f"error: cannot reach Redis: {type(exc).__name__}\n")
    try:
        database = Database()
    except KeyError as exc:
        fail("an environment variable is not set", exc)
    except psycopg.Error as exc:
        fail("cannot reach the database", exc)

    with client, closing(database.conn):
        try:
            if not database.lock():
                parser.exit(2, "error: another ingestion process is already running on this database\n")
            pipeline = Pipeline(client, database, reference)
            run_until_stopped(pipeline, args.drain)
        except psycopg.Error as exc:
            fail("the database failed", exc)
        except redis.RedisError as exc:
            fail("Redis failed", exc)

    for stream, n in pipeline.totals.items():
        duplicates = n["received"] - n["stored"] - n["quarantined"]
        print(f"{stream}: {n['received']} received, {n['stored']} stored ({n['late']} of them late), "
              f"{duplicates} duplicates, {n['quarantined']} quarantined")
    print(f"{pipeline.window_rows} window rows written, largest lag {pipeline.max_lag_s:.2f} s")


def run_until_stopped(pipeline: Pipeline, drain: bool) -> None:
    """Ctrl-C or SIGTERM stops after the current batch, a second one at once. Then only the summary is left."""
    forced = False

    def stop(*_):
        nonlocal forced
        if pipeline.stopping:
            forced = True
            raise KeyboardInterrupt
        pipeline.stopping = True

    for number in STOP_SIGNALS:
        signal.signal(number, stop)
    try:
        pipeline.run(drain)
    except (KeyboardInterrupt, psycopg.Error, redis.RedisError):
        if not forced:  # the libraries can turn the interrupt into an error of their own
            raise
    finally:
        for number in STOP_SIGNALS:
            signal.signal(number, signal.SIG_IGN)


if __name__ == "__main__":
    main()
