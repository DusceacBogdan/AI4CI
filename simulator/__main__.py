"""Command line: python -m simulator --config configs/plant.yaml --seed 1 --duration 2h --out DIR"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from pydantic import ValidationError

from simulator.config import load_config
from simulator.run import publish, simulate, write_jsonl


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m simulator", description="Simulate the water plant.")
    parser.add_argument("--config", default="configs/plant.yaml")
    parser.add_argument("--seed", type=int, help="overrides seed in the config")
    parser.add_argument("--duration", help="overrides duration in the config, e.g. 90s, 30m, 2h, 1d")
    parser.add_argument("--out", type=Path, help="directory for telemetry.jsonl and modbus.jsonl")
    parser.add_argument("--redis", help="Redis URL, e.g. redis://localhost:6379/0")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="simulated seconds per wall second when publishing; 0 = as fast as possible")
    parser.add_argument("--run-id", help="run id sent with each Redis entry (default seed-<seed>)")
    args = parser.parse_args(argv)
    if not args.out and not args.redis:
        parser.error("give --out, --redis or both")

    try:
        cfg = load_config(args.config, seed=args.seed, duration=args.duration)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'config'}: {e['msg']}" for e in exc.errors())
        parser.exit(2, f"error: invalid config {args.config}: {problems}\n")
    except (OSError, yaml.YAMLError) as exc:
        parser.exit(2, f"error: cannot read config {args.config}: {' '.join(str(exc).split())}\n")
    run = simulate(cfg, run_id=args.run_id)
    if args.out:
        write_jsonl(run, args.out)
        print(f"wrote {len(run.telemetry)} telemetry and {len(run.modbus)} modbus events to {args.out}")
    if args.redis:
        import redis

        count = publish(run, redis.Redis.from_url(args.redis), args.speed)
        print(f"published {count} events to {args.redis} as run {run.run_id}")


if __name__ == "__main__":
    main()
