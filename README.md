# AI4CI

Attack detection and response for a simulated water treatment plant (AI for Connected Industries project).

## Documentation

All project documents live in [`docs/`](docs/README.md).

**Milestone 1: RFC** ([PDF](docs/RFC%20Attack%20Detection%20for%20a%20Simulated%20Water%20Treatment%20Plant.pdf))

**Milestone 2: architecture and implementation plan** ([full document](docs/milestone-2-architecture.md))

- [Architecture diagram](docs/milestone-2-architecture.md#31-components-and-data-flow)
- [Evaluation plan](docs/milestone-2-architecture.md#6-evaluation) and [failure scenario pass criteria](docs/milestone-2-architecture.md#65-main-failure-scenario-drift)
- [Weekly timeline](docs/milestone-2-architecture.md#7-implementation-plan) and [plan change log](docs/plan-changes.md)

**Results**

- Week 3: [each attack plotted in both streams](docs/results/week-3-attacks.ipynb) (notebook)
- [Baselines](docs/results/baselines/README.md): static rules, persistence and majority class on the validation runs
- [M1](docs/results/m1/README.md): the network anomaly detector next to the static rules
- [M2](docs/results/m2/README.md): the process twin, its detection of spoofing and its prediction errors
- [M3](docs/results/m3/README.md): the attack classifier next to simple rules, per window and per alarm
- [Model server](docs/results/model-server/README.md): its answers next to direct calls, and the time of a request
- [Online trigger](docs/results/trigger/README.md): recall and false alarms next to the static rules alone, and [the live path](docs/results/trigger/live/README.md) next to the offline calculation

## Quick start

Requirements: Docker with Docker Compose, and Python 3.11 or newer.

```bash
# 1. Infrastructure: Redis, TimescaleDB and MLflow
cp .env.example .env          # then change the passwords in .env
docker compose up -d
docker compose ps             # all three services should report "healthy"

# 2. Python code and tests
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" -c constraints.txt   # the versions that CI tests
pytest
```

| Service | Address | Purpose |
| --- | --- | --- |
| Redis | `localhost:6379` | Event streams `telemetry.raw` and `modbus.raw` |
| TimescaleDB | `localhost:5432`, database `plant` | Events, features, decisions; labels in the `ground_truth` schema |
| MLflow | <http://localhost:5001> | Model registry (port 5001 because macOS uses 5000) |

The three ports are open on this machine only (127.0.0.1), because Redis and MLflow have no login. If your containers are older than this setting, run `docker compose up -d` once. The data stays.

The database schema is created from `db/init/` the first time the TimescaleDB volume starts. To recreate it from scratch: `docker compose down -v && docker compose up -d`.

Online services connect as `app_role`, which cannot read the `ground_truth` schema. Only offline ETL and evaluation use `etl_role`, so labels cannot leak into model inputs.

### Simulator

Settings are in `configs/plant.yaml`. The same seed and settings always give the same run, including the attacks. The run id is `seed-<n>-` plus a short hash of the settings, for example `seed-1-3fa9c2`; `--run-id` sets another one.

```bash
python -m simulator --seed 1 --duration 2h --out data/run1    # write telemetry.jsonl and modbus.jsonl
python -m simulator --seed 1 --duration 2h --redis redis://localhost:6379/0 --speed 60    # publish at 60x real time
```

**Attacks.** A scenario file is a small YAML file merged over the config. `configs/scenarios/attacks.yaml` injects one attack of each type into one day, at moments drawn from the seed.

```bash
python -m simulator --scenario configs/scenarios/attacks.yaml --seed 1 --out data/attacks1
```

Attacks on the process start at a moment when they have an effect (water is flowing) and no normal write disturbs them. To choose the time or a parameter yourself, set it in the scenario, for example `{type: sensor_spoofing, start: 2h, duration: 20m, target: PLC-3}`. A given start is taken as it is. If given starts are close together, set the durations too, because a duration that is left out is drawn from the seed.

| Attack | What happens | Default length |
| --- | --- | --- |
| `reconnaissance` | An unknown host reads registers 40001 to 40050 of one PLC, 10 per second | 30 to 90 s |
| `malicious_setpoint` | The operator station sets the chlorine dosing rate to 75 to 200 g/h, then restores it. About half of these attacks push chlorine above the safe 1.0 mg/L | 15 to 25 min |
| `sensor_spoofing` | A normal-looking setpoint write moves the chlorine (PLC-2, default) or the pressure (PLC-3) while the sensors show the 5 minutes before it again | 15 to 20 min |
| `command_flood` | An unknown host rewrites registers with their current values at 50x the normal command rate | 30 to 90 s |

**Labels.** With `--out`, a run with attacks also writes `attacks.jsonl`. With `--registry`, labels go to the table `ground_truth.attack_registry`, and running the same run id again replaces them. Labels never appear in the event streams. All labels are written before the run starts, so after an interrupted run some can lie later than its last event. Both `start_ts` and `end_ts` belong to the attack: a malicious setpoint is restored exactly at `end_ts`. The database settings come from the environment:

```bash
set -a; source .env; set +a
python -m simulator --scenario configs/scenarios/attacks.yaml --seed 1 --out data/attacks1 --registry
```

**Control API.** With `--redis`, `--control-port` lets other programs act on the plant during the run. It listens on 127.0.0.1 only and stops with the run. Actions apply from the next simulated second. The API never shows true plant values or attack information.

```bash
python -m simulator --redis redis://localhost:6379/0 --speed 10 --control-port 8010

curl localhost:8010/state
curl -X POST localhost:8010/actions/block_source -H 'Content-Type: application/json' -d '{"src_ip": "10.0.1.99"}'
curl -X DELETE localhost:8010/actions/block_source/10.0.1.99
curl -X POST localhost:8010/actions/set_plc_safe_mode -H 'Content-Type: application/json' -d '{"plc_id": "PLC-2"}'
curl -X DELETE localhost:8010/actions/set_plc_safe_mode/PLC-2
```

`block_source` drops commands from an address before they reach a PLC. `set_plc_safe_mode` puts a PLC's setpoints at safe values and rejects writes; water output falls to 70% of demand while it is on. Blocking a source does not undo what it already wrote.

### Ingestion

Ingestion reads both Redis streams, checks every event and stores it in TimescaleDB. It also builds one row of features per PLC for every 30 s window (table `window_features`, code in `features/windows.py`). It connects as `app_role` and takes the database settings from the environment. Only one process can run per database.

```bash
set -a; source .env; set +a
python -m ingestion --redis redis://localhost:6379/0            # run until Ctrl-C
python -m ingestion --redis redis://localhost:6379/0 --drain    # process what is in the streams, close all windows, exit
```

Windows follow the event time, so the speed of the simulator does not matter. A window closes at the first event of its run that is 5 s or more past its end. The last windows of a run therefore stay open until `--drain` closes them. Stop the running service before a drain, because only one process may run. A drain during a live simulation cuts the current window short.

| Event | What happens to it |
| --- | --- |
| Late | It arrived after its window had closed. It is stored with `is_late = true` and does not change that window. If it is the newest write or reading so far, later windows use it |
| Duplicate | The same event is stored already. It is counted and dropped. The key is the stage and `seq` for telemetry and the `txn_id` for Modbus, within one run |
| Quarantined | It breaks the schema, its key belongs to a stored event with other content, or its time is more than 5 minutes away from the newest event of its run. It goes to the table `quarantine` with the reason. `received_at` there is the time it reached Redis |

The process can be stopped or killed at any moment, and the next start continues where it stopped. Entries of windows that were still open are read again then, and count as duplicates. A lost connection to Redis or the database ends the process with an error, and nothing restarts it by itself.

Every simulation needs its own run id. The same seed and settings give the same default id, so the events of such a second run count as duplicates. Set another id with `--run-id` when you publish it.

Two limits to know:

- **Clock:** the first event of a run is trusted. If its time is wrong, or if both streams have a gap of more than 5 minutes, the rest of the run ends in quarantine. A new run id starts fresh.
- **Memory:** nothing trims the Redis streams. One simulated day takes about 39 MB.

**Features.** The names in `window_features.features` follow `features/windows.py`. These need an explanation:

| Feature | Meaning |
| --- | --- |
| `sp_<register>` | Setpoint in force at the end of the window: the last accepted write, or the register default before the first one |
| `unplanned_writes` | Writes that match no planned change. A match needs the register, the value and the time of the maintenance schedule, so ordinary operator writes count as unplanned |
| `in_maintenance` | 1 if a maintenance window with a planned change for this PLC overlaps the window |
| `new_source_registers` | Pairs of source address and register that this run has not seen before |
| `write_gap_min_s` | Shortest time between two writes to this PLC, including the last write before the window. At most 3600, also when there is nothing to measure |
| `<sensor>_last`, `<sensor>_mean` | Latest reading at the end of the window, which can come from an earlier window, and the mean over this window |
| `telemetry_age_s` | Age of the latest reading at the end of the window |
| `safe_mode`, `safe_mode_any` | This PLC, or any PLC, is in safe mode |

Ingestion does not know about safe mode yet. Both flags stay 0 and `sp_<register>` keeps the old value until actions are recorded.

### Offline ETL

The offline ETL builds snapshots: folders with labelled feature rows for training and evaluation. It uses the feature code of ingestion.

```bash
python -m etl split train validation validation_known_source    # about 20 s, writes data/snapshots/<split>/
python -m etl split sweep sweep_validation trial                # about 20 s, for M2

set -a; source .env; set +a
python -m etl run RUN_ID                                        # a run that ingestion stored, writes data/snapshots/RUN_ID/
```

`split` simulates the runs of a split in [`configs/splits.yaml`](configs/splits.yaml). It needs no Docker service. Do not build the split `test` before the final check of a finished model.

| Split | Seeds | Use |
| --- | --- | --- |
| `train` | 1 to 20 | Training of all models |
| `validation`, `validation_known_source` | 21 to 25 | Thresholds and comparison of the detectors |
| `sweep` | 101 to 108 | Training of M2 only |
| `sweep_validation` | 109 and 110 | Errors of the M2 rollouts |
| `trial` | 81 to 99 | Measures the finished M2 on days like the test runs. Nothing is chosen on it |
| `test` | 26 to 35 | Final check |

A sweep is a day without attacks and without lost events. Every register is written again after 5 to 15 minutes, often far outside the operator range, and safe mode is switched on and off. [`etl/sweep.py`](etl/sweep.py) makes these changes, always at the start of a window. The run id is that of the simulator settings, so it does not tell a sweep from a plain run of the same scenario. The key `sweep` in the manifest does.

`run` reads all stored events of a run, late ones included, and the labels from the attack registry. It connects as `etl_role` and writes nothing to the database. It computes the features again and prints how many values differ from the ones ingestion stored. Late events are the reason for a difference: ingestion had already closed their window. A run without late events must show 0.

| File of a snapshot | Contents |
| --- | --- |
| `windows.parquet` | One row per run, PLC and window: the features, `label` (`normal` or the attack type) and `attack_id`. Features that a PLC does not have are null |
| `attacks.jsonl` | The labels, as the simulator writes them |
| `manifest.json` | Seeds, run ids, whether the runs are sweeps, the complete simulator config, the feature version, rows per label and the git commit. For a stored run: the comparison with the online features instead of seeds and config |

A row gets the label of an attack if the PLC is its target and the window overlaps the attack. Training on normal data also leaves out the windows that start within 5 minutes after an attack on the same PLC, because chlorine needs that long to settle.

### Replay

Replay publishes recorded events again, under a new run id. They keep their original timestamps, so ingestion needs no change.

```bash
python -m etl replay --dir data/run1 --redis redis://localhost:6379/0 --as run1-again --speed 60
python -m etl replay --run-id RUN_ID --redis redis://localhost:6379/0 --as again --speed 0    # from TimescaleDB, as fast as possible
```

- Events go out in the order of their timestamps, each one once. Arrival times are not stored, so a replay has no late events and no copies.
- Labels are not copied. A snapshot of a replayed run labels every row `normal`, so do not train on it.
- The new run id must differ from the old one. Otherwise ingestion drops everything as duplicates. A folder without `attacks.jsonl` does not tell its run id, so nothing warns you there.

### Baselines, M1, M2 and M3

The first two commands read `train` and the two validation splits. M2 and M3 need all splits from above except `test`.

```bash
python -m evaluation.baselines    # writes docs/results/baselines/
python -m training.m1             # writes docs/results/m1/ and an MLflow run
python -m training.m2             # writes docs/results/m2/ and an MLflow run, about 2 minutes
python -m training.m3             # writes docs/results/m3/ and an MLflow run, about 6 minutes
```

The baselines are static rules for the detection, persistence for M2 and the majority class for M3. Detection is measured per attack and per alarm, never per window. [`evaluation/metrics.py`](evaluation/metrics.py) defines the terms.

M1 is an Isolation Forest on the Modbus features. It learns from windows without attacks. Its alarm threshold comes from the validation runs: searching down from the highest score, it is the last one before 3 false alarms per simulated day are first exceeded.

M2 predicts the sensors and pumps of the whole plant one window ahead, with one gradient boosting model for each. For chlorine, a straight line on the distance to the value that the dose leads to comes first. M2 gets the window before, the setpoints in force and safe mode. It is used in two ways:

- **Detection.** The residual of a sensor, averaged over the last 4 windows, shows a mismatch between commands and sensors. Chlorine at PLC-2 and pressure at PLC-3 raise an alarm. Each has its own threshold, chosen on the validation runs: the lowest one with at most *k* false alarms and at most 5% of the attack-free windows of its PLC flagged. *k* is the same for both sensors, and the largest for which both together give at most 1 false alarm per simulated day.
- **Simulation.** Fed with its own predictions, M2 shows what a setpoint change or safe mode does over the next minutes.

M3 gives each window a probability for normal operation and for each of the four attack types. It is a gradient boosting classifier on inputs that mean the same at every PLC. One of them is the residual of M2. Another one is the time since a setpoint changed. So M3 needs the rows of the last 41 windows of all PLCs, or all rows since the start of the run. It is compared with simple rules that count commands, check the setpoints and use the alarm of M2.

[`models/m1.py`](models/m1.py), [`models/m2.py`](models/m2.py) and [`models/m3.py`](models/m3.py) hold what serving needs, next to the shared `load()` in [`models`](models/__init__.py) and the [model server](#model-registry-and-model-server). [`training/m2.py`](training/m2.py) fits M2 and chooses its thresholds, [`evaluation/m2.py`](evaluation/m2.py) measures its prediction errors, and [`training/m3.py`](training/m3.py) fits M3. The M2 residuals of a training day come from an M2 that has not learned from this day. [`evaluation/m3.py`](evaluation/m3.py) holds the simple rules and measures the alarms.

All three trainings log parameters, metrics and the model file to MLflow at `http://localhost:5001`, in the experiments `m1`, `m2` and `m3`. `MLFLOW_PORT` changes the port and `MLFLOW_TRACKING_URI` the whole address. A user and a password belong in `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`, not in the address. The charts need matplotlib: `pip install -e ".[notebook]" -c constraints.txt`.

### Model registry and model server

The registry in MLflow keeps numbered versions of M1, M2 and M3. The alias `champion` names the version in use, `challenger` the candidate to replace it.

```bash
python -m training.registry register                       # the published models of docs/results/
python -m training.registry promote m1 m2 m3 --reason "how the test set was checked"
python -m models                                           # serves the champions on http://127.0.0.1:8020
python -m evaluation.model_server                          # in a second terminal: writes docs/results/model-server/
```

`register` makes a model the challenger if there is no champion yet, or if it beats the champion on the validation runs. It reads the MLflow run from `docs/results/<model>/summary.json`. That run must be in your own MLflow, so train the models here first if it is not. The server refuses a model that was trained with another scikit-learn version than the one installed. `promote` makes the challengers the champions, all of the named ones or none. That is a decision by hand, after a check on the test set. The reason is stored with the version. To go back to an older version, move the alias `champion` in the MLflow page and call `/reload`.

| Endpoint | Rows to send | Answer |
| --- | --- | --- |
| `POST /score` | The last 5 windows | M1 score per PLC, M2 residual per sensor, and the thresholds of both models |
| `POST /classify` | The last 41 windows | Probability of all five classes per PLC, from M3 |
| `GET /models` | | The versions in use |
| `POST /reload` | | Loads the champions again. If one fails, all models in use stay and the status is 503 |

The answers are for the newest window. Every answer names the model versions behind it. A score at its threshold or above is an alarm. A request holds the rows of all three PLCs for each window, as ingestion stores them in `window_features`:

```json
{"feature_version": 1, "from_run_start": false,
 "rows": [{"window_start": "2026-12-01T08:00:00Z", "plc_id": "PLC-1", "features": {"reads": 15, "...": 0}}]}
```

Set `from_run_start` to `true` if the run has fewer windows than needed, and send all of them. Without it, too few windows are an error, because the answer would miss attacks. An M2 residual is `null` in the first 4 windows of a run, and in a window without readings and up to 4 windows after it. Wrong rows get the status 422 and one line. The [brief](docs/briefs/model-server.md) has the details.

After a new M2 is promoted, train M3 again, because M3 learns from the residuals of M2. MLflow has no login here, and the server runs code from the model files. So do not open the port of MLflow to the network.

### Live alerts

The trigger checks every closed window with three static rules, M1 and M2. A window of a PLC in which at least one of them fires is an alert. Alerts of a PLC that lie close together are one incident. The [brief](docs/briefs/online-trigger.md) has the details. The [demo](docs/demo/live-detection/README.md) shows it as a recording.

**Once**, after the quick start. The trainings take about 10 minutes together. Skip what you have done already.

```bash
set -a; source .env; set +a
python -m etl split train validation validation_known_source sweep sweep_validation trial
python -m training.m1 && python -m training.m2 && python -m training.m3
python -m training.registry register
python -m training.registry promote m1 m2 m3 --reason "first models of this MLflow"
python -m evaluation.trigger choose      # the thresholds for these models, writes configs/trigger.yaml
```

If your database is older than the trigger, add its tables. A new one has them. The data stays:

```bash
docker compose exec timescaledb sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /docker-entrypoint-initdb.d/003_trigger.sql'
```

**Then**, each one in its own terminal, with the virtual environment active and in this order:

```bash
python -m models                                                                    # 1. model server
set -a; source .env; set +a; python -m ingestion --redis redis://localhost:6379/0   # 2. ingestion
set -a; source .env; set +a; python -m ingestion.trigger                            # 3. trigger, prints the incidents
set -a; source .env; set +a; python -m simulator --scenario configs/scenarios/attacks.yaml --seed 41 \
    --redis redis://localhost:6379/0 --speed 600 --registry --run-id demo-1         # 4. a day with four attacks, 2.4 minutes
```

The third terminal shows a line when an incident starts, when another input joins it, and when it ends:

```
2026-12-01 13:48:30 demo-1 PLC-2 INCIDENT 3 opened by m2 (m1 0.4101, m2 0.0150)
2026-12-01 14:08:30 demo-1 PLC-2 incident 3 closed, last alert 14:03:00
```

The time is the start of the window in simulated time. With the published models, this day gives seven incidents: one for each attack, and three false ones by M1. A second run needs another `--run-id`. The last windows of a run stay open until you stop ingestion with Ctrl-C and close them with `python -m ingestion --redis redis://localhost:6379/0 --drain`. `python -m ingestion.trigger --drain` checks everything that is closed, and exits.

```bash
python -m evaluation.trigger runs demo-1      # compares the stored alerts with an offline calculation, shows the attacks
docker compose exec timescaledb sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT * FROM incidents ORDER BY incident_id"'
```

`evaluation.trigger runs` replaces the published page in `docs/results/trigger/live/`. The scenarios `configs/scenarios/only_*.yaml` hold one attack each, in 3 hours. `repeated_flood.yaml` holds two floods from the address of the HMI.

| Input | Fires when |
| --- | --- |
| `unknown_source` | A command came from an address outside the asset inventory |
| `setpoint_range` | A setpoint in force is outside the range operators use |
| `write_count` | More than 2 writes came in one window, the most in normal training data. The number fits this simulated plant only |
| `m1` | The traffic is unusual: the M1 score is at its threshold or above |
| `m2` | Chlorine (PLC-2) or pressure (PLC-3) does not fit the commands, averaged over 4 windows |

- **Tables.** `alerts` has one row per window and PLC with the inputs that fired and both scores. `incidents` has the start, the end and all inputs of an incident. `trigger_windows` has one row per checked window.
- **An incident ends** 11 windows (5.5 minutes) after its last alert. `opened_at` and `closed_at` are the start of the first and the end of the last window with an alert.
- **Silent models.** If the model server does not answer or has other models, the rules go on alone. The trigger prints `MODELS SILENT` with the reason, again when the reason changes, and `trigger_windows.problem` holds it for every such window. `unknown` lists the inputs without an answer. An empty list of alerts means a quiet plant only if `unknown` is empty as well.
- **Restart.** The trigger can be stopped or killed at any moment. The next start goes on after the last checked window. Only one process can run per database.
- **New models.** `configs/trigger.yaml` counts for one pair of models. After a promotion, run `python -m evaluation.trigger choose`, stop the trigger, call `/reload` on the model server and start the trigger again. The windows wait in the database meanwhile.
- **No events, no alerts.** If both streams stop, no window closes, and the trigger cannot see it.

## Repository layout

| Folder | Contents |
| --- | --- |
| `common/` | Event schemas, PLC registers and reference data shared by all components |
| `simulator/` | Plant physics, normal traffic, attacks, control API |
| `ingestion/` | Validator, deduplication, quarantine, window builder, online trigger |
| `features/` | Feature code shared by online and offline processing |
| `models/`, `training/` | Model server and training scripts |
| `etl/` | Offline ETL: snapshots of simulated and stored runs, sweep runs, event replay |
| `decision/` | MCP server, decision policies, guardrails |
| `ui/` | Backend API and operator UI |
| `evaluation/` | Scenario suite, metrics, baselines and prediction errors |
| `db/init/` | Database schema and roles |
| `configs/` | Simulator, scenarios, data splits and thresholds of the trigger |
| `tests/` | Unit tests, and integration tests that are skipped when the Docker services are not running |
