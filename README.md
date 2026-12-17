# AI4CI

Attack detection and response for a simulated water treatment plant (AI for Connected Industries project).

## Documentation

All project documents live in [`docs/`](docs/README.md).

**Milestone 1: RFC** ([PDF](docs/RFC%20Attack%20Detection%20for%20a%20Simulated%20Water%20Treatment%20Plant.pdf))

**Milestone 2: architecture and implementation plan** ([full document](docs/milestone-2-architecture.md))

- [Architecture diagram](docs/milestone-2-architecture.md#31-components-and-data-flow)
- [Evaluation plan](docs/milestone-2-architecture.md#6-evaluation) and [failure scenario pass criteria](docs/milestone-2-architecture.md#65-main-failure-scenario-drift)
- [Weekly timeline](docs/milestone-2-architecture.md#7-implementation-plan) and [plan change log](docs/plan-changes.md)

## Quick start

Requirements: Docker with Docker Compose, and Python 3.10 or newer.

```bash
# 1. Infrastructure: Redis, TimescaleDB and MLflow
cp .env.example .env          # then change the passwords in .env
docker compose up -d
docker compose ps             # all three services should report "healthy"

# 2. Python code and tests
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

| Service | Address | Purpose |
| --- | --- | --- |
| Redis | `localhost:6379` | Event streams `telemetry.raw` and `modbus.raw` |
| TimescaleDB | `localhost:5432`, database `plant` | Events, features, decisions; labels in the `ground_truth` schema |
| MLflow | <http://localhost:5001> | Model registry (port 5001 because macOS uses 5000) |

The database schema is created from `db/init/` the first time the TimescaleDB volume starts. To recreate it from scratch: `docker compose down -v && docker compose up -d`.

Online services connect as `app_role`, which cannot read the `ground_truth` schema. Only offline ETL and evaluation use `etl_role`, so labels cannot leak into model inputs.

Run the simulator (settings in `configs/plant.yaml`):

```bash
python -m simulator --seed 1 --duration 2h --out data/run1    # write telemetry.jsonl and modbus.jsonl
python -m simulator --seed 1 --duration 2h --redis redis://localhost:6379/0 --speed 60    # publish at 60x real time
```

## Repository layout

| Folder | Contents |
| --- | --- |
| `common/` | Event schemas shared by all components |
| `simulator/` | Plant physics, normal traffic, attacks, control API |
| `ingestion/` | Validator, deduplication, quarantine, window builder |
| `features/` | Feature code shared by online and offline processing |
| `models/`, `training/` | Model server and training scripts |
| `etl/` | Offline ETL and event replay |
| `decision/` | MCP server, decision policies, guardrails |
| `ui/` | Backend API and operator UI |
| `evaluation/` | Scenario suite and metrics |
| `db/init/` | Database schema and roles |
| `configs/` | Simulator and scenario configuration |
| `tests/` | Unit tests |
