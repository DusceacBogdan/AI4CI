"""Command line: python -m simulator --config configs/plant.yaml --seed 1 --duration 2h --out DIR

See --help and the README for scenarios, the attack registry and the control API.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

import redis
import yaml
from pydantic import ValidationError

from common.schemas import MODBUS_STREAM, TELEMETRY_STREAM
from simulator.config import load_config
from simulator.run import Simulation, play


def port(text: str) -> int:
    if not (text.isdecimal() and 1 <= int(text) <= 65535):
        raise argparse.ArgumentTypeError("must be a number from 1 to 65535")
    return int(text)


def main(argv=None) -> None:
    try:
        run(argv)
    except KeyboardInterrupt:  # the files are closed and the control API is stopped by now
        print("interrupted", file=sys.stderr)
        sys.exit(130)


def run(argv) -> None:
    parser = argparse.ArgumentParser(prog="python -m simulator", description="Simulate the water plant.")
    parser.add_argument("--config", default="configs/plant.yaml")
    parser.add_argument("--scenario", type=Path,
                        help="small YAML file merged over the config, e.g. configs/scenarios/attacks.yaml")
    parser.add_argument("--seed", type=int, help="overrides seed in the config")
    parser.add_argument("--duration", help="overrides duration in the config, e.g. 90s, 30m, 2h, 1d")
    parser.add_argument("--out", type=Path,
                        help="directory for telemetry.jsonl and modbus.jsonl, plus attacks.jsonl (labels) "
                             "if the run has attacks")
    parser.add_argument("--redis", help="Redis URL, e.g. redis://localhost:6379/0")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="simulated seconds per wall second when publishing; 0 = as fast as possible")
    parser.add_argument("--run-id", help="run id sent with each Redis entry "
                                         "(default seed-<seed>-<hash of the settings>)")
    parser.add_argument("--registry", action="store_true",
                        help="write attack labels to TimescaleDB; needs the POSTGRES_* variables of .env")
    parser.add_argument("--control-port", type=port,
                        help="serve the control API on 127.0.0.1:PORT during the run (needs --redis)")
    args = parser.parse_args(argv)
    if not args.out and not args.redis:
        parser.error("give --out, --redis or both")
    if args.control_port and not args.redis:
        parser.error("--control-port needs --redis")

    def fail(message: str, exc: Exception) -> None:
        parser.exit(2, f"error: {message}: {' '.join(str(exc).split())}\n")

    source = f"{args.config} with {args.scenario}" if args.scenario else args.config
    try:
        cfg = load_config(args.config, args.scenario, seed=args.seed, duration=args.duration)
        sim = Simulation(cfg, run_id=args.run_id)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'config'}: {e['msg']}" for e in exc.errors())
        parser.exit(2, f"error: invalid config {source}: {problems}\n")
    except (OSError, yaml.YAMLError) as exc:
        fail(f"cannot read config {source}", exc)
    except ValueError as exc:  # attacks that cannot be placed
        fail(f"invalid config {source}", exc)

    client = None
    with ExitStack() as stack:  # closes Redis and stops the control API, also on errors
        if args.redis:
            try:
                client = stack.enter_context(redis.Redis.from_url(args.redis))
                client.ping()
            except (redis.RedisError, ValueError, TypeError) as exc:  # TypeError: an unknown option in the URL
                # The message may quote the URL, so only name the error.
                parser.exit(2, f"error: cannot reach Redis: {type(exc).__name__}\n")
        if args.control_port:
            from simulator.control import serve

            try:
                stack.enter_context(serve(sim, args.control_port))
            except OSError as exc:
                fail(f"cannot serve the control API on port {args.control_port}", exc)
        if args.registry:  # last, because it replaces the labels of an earlier run
            import psycopg

            from simulator.registry import store_labels

            try:
                store_labels(sim.run_id, sim.attacks)
            except KeyError as exc:
                fail("--registry needs an environment variable that is not set", exc)
            except psycopg.Error as exc:
                fail("cannot write to the attack registry", exc)
        try:
            counts = play(sim, args.out, client, args.speed if client else 0.0)
        except OSError as exc:
            fail(f"cannot write to {args.out}", exc)
        except redis.RedisError as exc:
            fail("lost Redis during the run", exc)

    # Never print args.redis: the URL may hold a password.
    print(f"run {sim.run_id}: {counts[TELEMETRY_STREAM]} telemetry and {counts[MODBUS_STREAM]} modbus events"
          + (f", written to {args.out}" if args.out else "") + (", published to Redis" if args.redis else ""))
    if args.registry:
        print(f"run {sim.run_id}: {len(sim.attacks)} labels in the attack registry")


if __name__ == "__main__":
    main()
