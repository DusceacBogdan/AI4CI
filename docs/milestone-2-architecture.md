# Milestone 2: System Architecture and Implementation Plan

**Project:** Attack Detection and Response for a Simulated Water Treatment Plant
**Status:** Proposal, November 2026. Changes to this plan are logged in [Section 9](#9-repository-layout-and-plan-changes).

---

## 1. Problem and industrial context

Water treatment plants are run by PLCs that control pumps and chemical dosing. Operators supervise them from a SCADA server over Modbus, a protocol with no authentication: any host on the control network can read or write PLC registers. Recent incidents in the US (2023) and Poland (2025) show that attackers reach these systems through internet-exposed interfaces and weak passwords.

Our system watches two event streams from a simulated plant: the **commands** sent to the PLCs and the **physical sensor readings** that result from them. Every command has a physical consequence, so a mismatch between the two is evidence of an attack. Some attacks, such as spoofed sensor readings, are invisible in either stream alone.

### Stakeholders

| Stakeholder | What they need from the system |
| --- | --- |
| Plant operator | Keep water within safe bands; approve or reject disruptive actions |
| Security analyst | Evidence and an explanation for each incident, so it can be investigated |
| Utility management | Incident records for regulatory reporting. In Romania, drinking water operators are essential entities under NIS2 (OUG 155/2024, Law 124/2025) |

### Decision supported

For each suspicious time window, the system decides whether to escalate and which action to take:

| Action | Effect in the simulator | Cost |
| --- | --- | --- |
| `no_action` | None | Attack continues if real |
| `raise_alert` | Incident shown to the operator | Operator time |
| `block_source` | Commands from a network source are dropped | Legitimate commands from that source are lost |
| `set_plc_safe_mode` | PLC setpoints frozen at safe values | Water output drops. **Always requires operator approval** |

**How actions end.** `block_source` and `set_plc_safe_mode` stay in force until the operator releases them in the UI. Safe mode is meant to be short: the safe setpoints stay in place after the release, so a hostile setpoint is gone while full water output returns. Blocking a source does not undo a setpoint it has already written.

### Scope

In scope: one simulated plant with three stages and three PLCs, two event streams, detection, decision and feedback into the simulation.
Out of scope: real PLC hardware, raw packet capture (the simulator emits already-parsed Modbus records), and multi-plant deployments.

---

## 2. Data sources

All data is simulated. The simulator is seeded and configured from a YAML file, so any run can be reproduced exactly.

### 2.1 The simulated plant

| Stage | PLC | Equipment | Key physical variables |
| --- | --- | --- | --- |
| Intake | `PLC-1` | Raw water pump, inlet valve | Inflow (L/s) |
| Dosing | `PLC-2` | Chlorine dosing pump | Dosing rate, chlorine concentration (mg/L), pH |
| Storage | `PLC-3` | Storage tank, outflow pump | Tank level (m), outflow (L/s), pressure (bar) |

Physics are simple mass-balance equations: the tank level changes with inflow minus outflow, and chlorine concentration follows the dosing rate divided by flow, with a lag. Water demand follows a daily cycle with noise and a configurable seasonal multiplier. Safe operating bands are set in the config.

### 2.2 Stream A: process telemetry

One event per stage every **5 seconds** (3 events per 5 s, about 52,000 per simulated day).

| Field | Type | Example | Notes |
| --- | --- | --- | --- |
| `ts` | timestamp (UTC) | `2026-12-01T08:00:05Z` | Simulated event time |
| `seq` | int | `1042` | Per-stage counter, used for deduplication and loss detection |
| `stage` | enum | `dosing` | `intake`, `dosing`, `storage` |
| `plc_id` | string | `PLC-2` | |
| `tank_level_m` | float, nullable | `3.42` | Storage only |
| `inflow_lps` / `outflow_lps` | float, nullable | `18.7` | |
| `pump_on` | bool | `true` | |
| `chlorine_mg_l` | float, nullable | `0.48` | Dosing only |
| `ph` | float, nullable | `7.3` | |
| `pressure_bar` | float, nullable | `2.1` | |
| `schema_version` | int | `1` | |

### 2.3 Stream B: Modbus command log

Event-driven and bursty. One record per Modbus transaction.

| Field | Type | Example | Notes |
| --- | --- | --- | --- |
| `ts` | timestamp (UTC) | `2026-12-01T08:00:03.412Z` | |
| `txn_id` | string | `a91f...` | Unique, used for deduplication |
| `src_ip` | string | `10.0.1.20` | |
| `dst_plc` | string | `PLC-2` | |
| `function_code` | int | `6` | 3 = read registers, 6 = write one register, 16 = write many |
| `register` | int | `40012` | |
| `value` | int, nullable | `55` | Written value (writes only) |
| `status` | enum | `ok` | `ok`, `exception` |
| `schema_version` | int | `1` | |

Normal traffic has three sources with different rhythms:

| Source | Pattern | Default rate |
| --- | --- | --- |
| HMI polling | Regular reads of each PLC, with jitter | Every 2 s per PLC |
| Operator writes | Poisson process, higher during day shift | Configurable (for example 4/h by day, 0.5/h at night) |
| Engineering workstation | Rare writes, only inside maintenance windows | Scheduled |

### 2.4 Injected attacks

| Attack | What the simulator does | Visible in |
| --- | --- | --- |
| Reconnaissance | Burst of reads across many registers from an unknown host | Modbus stream only |
| Malicious setpoint | Write to the dosing setpoint outside any planned change | Both, but resembles a legitimate change |
| Sensor spoofing | Reported readings are replayed while the true process drifts | Only the mismatch between the streams |
| Command flood | Commands at 50x the normal rate | Modbus stream, and load on our ingestion |

### 2.5 Imperfections (on purpose)

Arrival jitter of 0 to 2 s, about 2% lost events, about 0.5% duplicates, Gaussian sensor noise, and optional slow calibration drift on one sensor. These force the ingestion layer to handle realistic data problems, as in Seminar 2.

The drift scenario (Section 6.5) needs four more settings in the simulator: a start and an end for the calibration drift, a time at which the sensor is recalibrated, a seasonal multiplier that rises during a run, and a time range for attacks with a drawn start.

### 2.6 Reference data and labels

- **Asset inventory:** maps IP addresses to roles (HMI, operator station, engineering workstation).
- **Maintenance schedule:** planned windows and planned setpoint changes. This is the context that separates a planned change from an attack.
- **Attack registry (labels):** `attack_id`, `type`, `start`, `end`, `target_plc`, `src_ip`, parameters. The simulator writes it directly to a separate database schema. It **never passes through the event streams** and is readable only by offline ETL and evaluation code, so labels cannot leak into model inputs.
- **Operator feedback:** each approved or rejected action is stored and becomes an additional label.

### 2.7 How new data enters the system

The simulator publishes JSON events to two Redis Streams, `telemetry.raw` and `modbus.raw`. It runs on a simulated clock with a speed factor: 1x for live demos, and much faster to generate training data.

In a real plant, telemetry would come from the SCADA historian (for example over OPC UA) and Modbus records from a passive network tap parsed by a tool such as Zeek. Our ingestion contract is the parsed record, so swapping the simulator for real sources would only require new adapters.

**Why Redis Streams and not Kafka:** our nominal load is a few events per second, and a few hundred per second during the flood test. Redis Streams gives us consumer groups and replay by message ID on a single node, with far less operational work. The flood scenario will show whether this choice holds.

---

## 3. System architecture

### 3.1 Components and data flow

```mermaid
flowchart LR
  subgraph SIM["Simulation (outside the system boundary)"]
    PHY["Plant physics<br/>3 stages, 3 PLCs"]
    ATK["Attacker module"]
    CTRL["Simulator control API"]
    REG[("Attack registry<br/>labels only")]
  end

  subgraph ING["Ingestion"]
    RS1[["Redis stream<br/>telemetry.raw"]]
    RS2[["Redis stream<br/>modbus.raw"]]
    VAL["Validator<br/>schema check, dedupe"]
    DLQ[["Quarantine<br/>invalid events"]]
  end

  subgraph ONL["Online processing"]
    WIN["Window builder<br/>30 s per PLC, as-of join"]
    TRG["Trigger detector"]
    MS["Model server<br/>M1, M2, M3"]
  end

  subgraph DEC["Decision layer"]
    DM["Decision maker<br/>Jev, LLM agent or code policy"]
    MCP["MCP server<br/>typed tools"]
    GR["Guardrails<br/>allowlist, approval, fallback"]
  end

  subgraph STO["Storage"]
    TS[("TimescaleDB")]
    MLF[("MLflow<br/>model registry")]
  end

  subgraph OFF["Offline"]
    ETL["Offline ETL<br/>training sets, replay"]
    TRN["Training jobs"]
    DRF["Drift monitor"]
  end

  subgraph UIF["Interfaces"]
    API["Backend API<br/>FastAPI"]
    UI["Operator UI<br/>Streamlit"]
  end

  ATK -->|commands, spoofed readings| PHY
  ATK -.->|ground truth| REG
  PHY --> RS1
  PHY --> RS2
  RS1 --> VAL
  RS2 --> VAL
  VAL -->|invalid| DLQ
  VAL -->|raw events| TS
  VAL --> WIN
  WIN -->|features| TS
  WIN --> TRG
  TRG -->|scores| MS
  TRG -->|alert| DM
  DM <-->|tool calls| MCP
  MCP --> MS
  MCP -->|reads| TS
  DM -->|proposed action| GR
  GR -->|approval request| API
  API <--> UI
  API --> TS
  GR -->|action| CTRL
  CTRL -->|feedback| PHY
  TS --> ETL
  REG --> ETL
  ETL --> TRN
  TRN -->|register| MLF
  MLF -->|load champion| MS
  TS --> DRF
  ETL -.->|replay| RS1
  ETL -.->|replay| RS2
```

The system boundary is the edge of the `Simulation` box. Everything inside it stands in for the real plant; everything outside it is what we build and would keep if the plant were real.

### 3.2 What happens during an incident

```mermaid
sequenceDiagram
  participant W as Window builder
  participant T as Trigger
  participant D as Decision maker
  participant M as MCP server
  participant S as Model server
  participant G as Guardrails
  participant O as Operator UI
  participant P as Simulator

  W->>T: 30 s window features for one PLC
  T->>D: alert with the inputs that fired
  loop evidence gathering, at most 4 steps
    D->>M: chosen tool
    M->>S: e.g. classify_incident
    S-->>M: result
    M-->>D: evidence
  end
  D->>M: simulate_actions(candidates)
  M->>S: M2 rollout for each action
  S-->>D: predicted outcome per action
  D->>G: proposed action and confidence
  alt safe mode or low confidence
    G->>O: approval request with explanation
    O-->>G: approve or reject
  end
  G->>P: execute via control API
  P-->>W: plant state changes (feedback loop)
  opt block or safe mode in force
    O->>G: release
    G->>P: lift via control API
  end
```

### 3.3 Component responsibilities

| Component | Technology | Responsibility |
| --- | --- | --- |
| Simulator | Python, NumPy | Plant physics, normal traffic, attacks, control API for actions |
| Broker | Redis Streams | Decouples the simulator from ingestion; supports replay |
| Validator | Python, Pydantic | Schema checks, deduplication by `seq` and `txn_id`, quarantine of invalid events |
| Window builder | Python | Per-PLC 30 s tumbling windows, as-of join of the latest telemetry, setpoints in force carried over from earlier windows, feature computation |
| Trigger detector | Python | Alert if a static rule, the M1 score or an M2 residual fires. Tuned for **recall** within a false alarm limit (Section 4.1) |
| Model server | FastAPI | Serves M1, M2 and M3; loads models from MLflow |
| MCP server | Python MCP SDK | Exposes models, data queries and actions as typed tools |
| Decision maker | Pluggable policy | Chooses tools and the final action (Section 4.2) |
| Guardrails | Python | Action allowlist, approval for safe mode, release of blocks and safe mode, rule-based fallback, alert-only degraded mode while drift is flagged |
| Storage | TimescaleDB (PostgreSQL) | Raw events, features, alerts, decisions, actions, feedback |
| Model registry | MLflow | Model versions, metrics, `champion` and `challenger` aliases |
| Offline ETL | Python, SQL, Parquet | Training datasets, label joins, event replay |
| Drift monitor | Python | Checks the tank level against the measured flows, and compares water demand and the M2 residual with the training reference |
| Backend and UI | FastAPI, Streamlit | Live plant view, incidents, approvals, release of actions, sensor recalibration, decision traces |

Everything runs with Docker Compose on one machine.

### 3.4 Storage design

| Table | Content |
| --- | --- |
| `telemetry_raw`, `modbus_raw` | Validated events (TimescaleDB hypertables) |
| `quarantine` | Invalid events with the reason for rejection |
| `window_features` | One row per PLC per 30 s window |
| `alerts`, `incidents` | Trigger outputs, with the inputs that fired, and grouped incidents |
| `trigger_windows` | One row per window that the trigger checked: inputs without an answer, why the models were silent, latency |
| `decisions` | Policy name, tool trace, proposed action, confidence, latency, model versions |
| `actions`, `operator_feedback` | Executed actions with the simulated time of their start and release, and operator responses |
| `drift_events` | Drift monitor output: check, feature, measured value, PLC, time flagged, time cleared |
| `ground_truth.attack_registry` | Labels, in a separate schema readable only by the ETL and evaluation database role |

Using a separate schema and database role makes label leakage a permission error rather than a convention.

### 3.5 Time alignment

Windows use event time, not arrival time. A window closes 5 s after its end (allowed lateness). Events arriving later are stored in the raw tables and flagged as late, but they do not change online features. Offline ETL recomputes features with all events, and we will measure the difference between online and offline features as part of the evaluation. Feature code is a single shared module used by both the window builder and the ETL, to avoid skew from duplicated logic.

---

## 4. AI decision takers

### 4.1 Detection and analysis models

| Module | Receives | Produces | Why it suits the role |
| --- | --- | --- | --- |
| **Trigger** | Static rules, M1 score and M2 residuals for each window | Alert or no alert | Runs on every window, so it must be cheap. Tuned for recall: a missed alert can never be recovered downstream |
| **M1, network anomaly detector** (Isolation Forest) | Modbus window features: read and write counts, unique sources, new source-register pairs, function code mix, write inter-arrival times, writes outside the maintenance schedule | Anomaly score | Unsupervised and trained on normal traffic only, so it can flag attack types it has never seen |
| **M2, process twin** (gradient-boosted regressors) | Current plant state, the setpoints in force, and the commands executed in the window | Predicted sensor values for the next window; the residual against observed values | Captures physical lag that plain correlation misses. Fast enough to simulate candidate actions several steps ahead |
| **M3, attack classifier** (gradient boosting) | PLC-agnostic Modbus traffic features with one count for all writes, context flags (`in_maintenance`, `safe_mode`, `safe_mode_any`), flags for a setpoint outside the operator range and for a sensor outside what such setpoints lead to, the time since the last setpoint change, and the capped OOF-normalized M2 residual of the row's alarm sensor (calibrated with temperature scaling) | Probability per class: normal, reconnaissance, malicious setpoint, spoofing, flood | Tabular, labelled data from the registry; permutation feature importance helps explain decisions |

A **setpoint in force** is the last accepted value written to that register, or the register's default before the first write. While a PLC is in safe mode it is the safe value, because safe mode changes setpoints without a Modbus write. M2 needs this input because a setpoint keeps acting long after the window in which it was written.

The **trigger** raises an alert when at least one of three inputs fires:

- **Static rules:** a command from an address outside the asset inventory, a setpoint in force outside the range operators use, or more than 2 writes to one PLC in a window. 2 is the most in any attack-free window of `train`, so the number fits this simulated plant only.
- **M1:** the score is above its threshold.
- **M2:** the residual of a sensor, averaged over the last 4 windows, is above the threshold of that sensor. One threshold for the largest residual of all sensors hides spoofing behind the noise of the others.

All thresholds are chosen on the validation runs, so that the three inputs together give at most **3 false alarms per simulated day**.

We start with gradient boosting for M2 because it trains fast and handles nonlinear relationships. If its multi-step predictions drift too much, we will test a small recurrent model.

### 4.2 The decision maker

The decision maker is the agent required by the brief. It is the only component that chooses actions, and it calls the other models through the MCP server.

It makes two kinds of decisions:

1. **Which tool to call next**, from a fixed list (`query_process_residuals`, `classify_incident`, `get_recent_commands`, `get_maintenance_schedule`, or `decide_now`).
2. **Which action to take**, from the four actions in Section 1.

Before the action decision, M2 simulates each candidate action over the next few minutes and writes the predicted outcome into the option text, for example whether the tank stays within its safe band and how much output is lost. Decisions with confidence below a threshold go to the operator.

The decision maker is a pluggable `Policy` interface, so we can run the same incidents through different implementations:

| Policy | How it decides | Why we include it |
| --- | --- | --- |
| **Jev** (decision model, via API) | Picks one option from the fixed list and returns a probability per option | A new class of model we want to learn; its typed output fits fixed answer sets |
| **LLM agent** (Claude via API, MCP client) | Reasons over evidence and calls tools itself; returns a structured action | Flexible reasoning and a readable explanation, at higher latency and cost |
| **Code-only policy** | Computes expected cost per action from M3 probabilities and M2 predicted outcomes; picks the lowest | Transparent reference for the other two |
| **Rule policy** | Fixed thresholds | Fallback when a model endpoint fails |

An LLM also writes a short incident explanation for the operator UI, whichever policy made the decision.

### 4.3 MCP tools

| Tool | Type | Backed by |
| --- | --- | --- |
| `query_network_anomaly(plc, window)` | Read | M1 |
| `query_process_residuals(stage, window)` | Read | M2 |
| `classify_incident(incident_id)` | Read | M3 |
| `simulate_actions(incident_id, actions)` | Read | M2 rollouts |
| `get_recent_commands(plc, minutes)` | Read | TimescaleDB |
| `get_maintenance_schedule(plc)` | Read | Reference data |
| `raise_alert`, `block_source`, `set_plc_safe_mode` | Action | Guardrails, then simulator control API |

Action tools never execute directly: every call passes through the guardrails.

---

## 5. Training and inference

### 5.1 Where training happens

Training runs offline as scripts in `training/`, never inside the online services. Training data comes from simulator runs at accelerated speed, processed by the offline ETL into Parquet snapshots. Each snapshot records the simulator config, seeds and git commit that produced it.

### 5.2 Data splits

Each simulation run is identified by its **seed**, the starting number of the simulator's random number generator. The same seed always reproduces the same run: the same noise, operator actions and attacks at the same moments. A different seed gives a new, equally realistic history.

We split by **simulation run**, not by random rows, because windows inside one run are strongly correlated. Because each run comes from a fixed seed, every split can be regenerated exactly:

| Split | Runs | Content |
| --- | --- | --- |
| Train | Seeds 1 to 20 | Normal operation and all attack types |
| Validation | Seeds 21 to 25 | Same attack types, new timings; used for thresholds |
| Sweep (M2 only) | Seeds 101 to 110, one simulated day each | No attacks. Setpoints are stepped far beyond the operator range (for dosing, the full 0 to 200 g/h the PLC accepts), and safe mode is switched on and off. Seeds 101 to 108 train M2; 109 and 110 validate its rollouts |
| Test | Seeds 26 to 35 | New timings plus one attack variant not seen in training (spoofing on a different stage) |

M1 and M2 are trained on attack-free windows only. M1 learns normal traffic from the train runs, so its score measures deviation from normal behavior. M2 learns the physics from the train and sweep runs, so its residual measures a mismatch between commands and sensor readings.

M2 needs the sweep runs because gradient boosting cannot predict beyond the values it was trained on. Without them, it would report a dangerous dose as safe when it simulates candidate actions. M1 and M3 never see the sweep runs, because their frequent setpoint changes are not normal traffic. M3 uses all windows with labels from the registry.

### 5.3 Storing and loading models

Every training run logs parameters, metrics and the model to MLflow. A model that beats the current `champion` on the validation runs is registered as `challenger`, and promoted manually after a test-set check. Each model stores the feature schema version it expects, and the model server refuses to load a model whose schema does not match.

The model server loads the `champion` versions at startup and exposes a `/reload` endpoint. Every row in `decisions` records the model versions used, so any decision can be traced back to the exact models behind it.

### 5.4 Inference during operation

| Step | Runs | Latency target |
| --- | --- | --- |
| Validation and windowing | Every event | Under 1 s behind real time at 1x speed |
| Trigger (rules + M1 + M2 residuals) | Every window | Under 100 ms per window |
| Decision (tools + action) | Only on alerts | Under 5 s per incident, excluding operator approval |

The decision maker itself needs no training: Jev and the LLM are used through their APIs. Fine-tuning the open NanoJev model with reinforcement learning on simulator outcomes is a stretch goal, not part of this commitment.

### 5.5 Retraining

The drift monitor runs two checks and also tracks the mean M2 residual:

| Check | What it compares | Flag raised when |
| --- | --- | --- |
| Tank balance (sensor drift) | The change in reported tank level over the last 3 hours, against the change that the measured inflow and outflow explain | The two differ by more than 3 cm |
| Demand (seasonal shift) | The outflow distribution over the last 24 hours, against the training reference (population stability index, PSI) | PSI exceeds 0.2 |

The demand check uses 24 hours because outflow follows a daily cycle: 6 hours of normal operation never look like a whole day. PSI is not applied to inflow or chlorine, because normal operator setpoint changes shift both of them from day to day.

Each flag is written to `drift_events`. While a flag is open, the affected PLC is in **degraded mode**: the guardrails cap automated actions at `raise_alert`, so `block_source` and `set_plc_safe_mode` need operator approval, and the UI shows a "model degraded" banner.

What follows depends on the flag:

- **Tank balance:** the level sensor is wrong, not the model. The operator recalibrates the sensor and confirms it in the UI. The flag stays open until then, also if the balance looks normal again: the check sees a sensor that is drifting, not one that stopped drifting at a wrong value. After a recalibration the check starts again with new readings only, because the correction itself is a jump in the level.
- **Demand:** we retrain on recent data plus operator feedback labels, and the retraining data becomes the new demand reference. In rows recorded while a tank balance flag was open, the tank level counts as missing, so no model learns the wrong readings.

Retraining is triggered manually in this project; the new model goes through the same `challenger` process before it replaces the `champion`.

---

## 6. Evaluation

### 6.1 Baselines

| Component | Baseline |
| --- | --- |
| Detection (trigger, M1) | Static rules: sensor values outside safe bands, writes from unknown IPs. The trigger is also compared with its own static rules alone, to show what M1 and M2 add |
| M2 process twin | Persistence model: next value equals current value |
| M3 classifier | Majority-class classifier (as in Seminar 2) |
| Decision maker | Rule policy |
| Two-stream design | Each model retrained with one stream removed |

### 6.2 Evaluation data

All results come from the test runs (seeds 26 to 35), organized as a scenario suite:

| Scenario | Purpose |
| --- | --- |
| Normal operation, 24 simulated hours | False alarm rate |
| Each attack type separately | Detection and response per attack |
| Malicious setpoint during a maintenance window | Hardest diagnosis case: attack versus planned change |
| Seasonal demand shift and sensor drift | Drift handling |
| Command flood at 50x | Ingestion under load |
| Decision model endpoint down | Fallback behavior |

**Simulated operator.** Nobody sits at the UI during a scenario run, so the scenario runner plays the operator, with the same rules for every policy:

- It answers an approval request after 2 simulated minutes. It approves if one of the flagged windows of the incident belongs to an attack in the registry, and rejects otherwise.
- It releases safe mode after 2 simulated minutes and a block after 5. A block placed during an attack with a drawn start therefore ends before the next one, which starts at least 10 minutes later.

This operator is always right, which a real one is not. We therefore also report the disruptive actions that a policy proposed on windows without an attack, whether or not they were executed. The policies never see the registry or the reason for an answer.

**Clock.** Runs are faster than real time, so a 5 s API call at 60x would take 5 simulated minutes. The scenario runner waits until ingestion has caught up and stops the simulated clock while a policy decides. It then lets the measured decision time pass in simulated seconds before the action applies. Time to contain therefore includes the decision and the approval, and does not depend on the speed of the run.

### 6.3 Metrics

| Level | Metrics |
| --- | --- |
| Detection | Recall and precision **per attack event** (not per point; we do not use point adjustment), time to detect, false alarms per simulated day |
| M2 | Mean absolute error per sensor against the persistence baseline; error growth over the rollout horizon |
| M3 | Macro F1, confusion matrix |
| Decision | Agreement with the best action known from the attack registry, precision of disruptive actions (proposed and executed), unnecessary safe-mode triggers, latency and API cost per incident |
| End to end | Time to contain, out-of-spec water volume (L), production lost to safe mode (L) |
| System | Ingestion lag, quarantined and late event rates, online versus offline feature difference |

### 6.4 Expected outputs

For each test run we produce a results table per metric, confusion matrices for M3, detection timelines that show each attack with its alerts and actions, and a comparison of the decision policies on identical incidents. We will report the comparison as measured, including cases where a simpler policy performs as well as or better than the decision model.

### 6.5 Main failure scenario: drift

Over a simulated season, water demand rises and one sensor slowly loses calibration. Models trained on the original conditions will see this as abnormal, and false alarms will rise. This is the most realistic way for the system to fail, because a system that cries wolf gets switched off by its operators.

**Setup.** Scenario file `configs/scenarios/drift.yaml`, run on test seeds 26 to 30. Each run covers 7 simulated days: day 1 normal, days 2 to 5 with demand rising steadily to 30% above normal and the storage tank level sensor drifting by +2 cm per hour, then recalibration of the sensor and retraining at the end of day 5, then days 6 and 7 with the retrained models and demand still 30% higher. Each run also injects 4 attacks during the drift period (one per attack type) so we can check that detection still works.

**Expected safe behavior.** The system must not let drift turn into disruptive actions. It should notice the drift, fall back to alert-only mode on the affected PLC, keep detecting real attacks, and return to normal false-alarm levels after recalibration and retraining.

**False alarm baseline.** P4 and P5 compare against a baseline, *B*: the mean number of false alarms per day over 35 normal days. These are the same five seeds, run for 7 days each with the original models and with no drift and no attacks. A single day may hold only a few false alarms, which makes it an unreliable reference.

**Pass criteria.** The scenario passes only if all five conditions hold on every one of the five seeds:

| # | Criterion | Metric | Threshold |
| --- | --- | --- | --- |
| P1 | Drift is noticed in time | Time from drift onset to the first tank balance flag raised after it in `drift_events` | ≤ 6 simulated hours |
| P2 | No disruptive action caused by drift | `block_source` or `set_plc_safe_mode` executed on windows with no attack in the registry | 0 |
| P3 | Attacks are still caught during drift | Event-wise recall on the 4 attacks injected during drift | ≥ 0.75 (at least 3 of 4) |
| P4 | False alarms stay bounded during drift | False alarms per day, and share of flagged windows, days 2 to 5 | ≤ 3 x *B* + 3, and ≤ 5% |
| P5 | Recalibration and retraining restore normal behavior | False alarms per day, and share of flagged windows, days 6 and 7 | ≤ 1.2 x *B* + 3, and ≤ 5% |

The fixed allowance of 3 false alarms per day covers chance. Days 6 and 7 may hold only a few false alarms, so their count varies even when nothing has changed.

The share of flagged windows counts the attack-free windows of the PLC with the highest share. It is needed because flagged windows close together count as one false alarm: an alarm that never stops would count once and pass.

**Evidence of a pass.** The command `python -m evaluation.run_scenario --scenario drift --seeds 26-30` produces:

- `docs/results/drift/summary.json`: the baseline *B* and every metric above per seed, with `"pass": true` or `false` per criterion and overall;
- `docs/results/drift/README.md`: the pass/fail table, the git commit, the model versions before and after retraining, the time of the recalibration, and a timeline plot of false alarms, drift flags and attacks;
- the `drift_events`, `alerts`, `decisions` and `actions` rows for each run, exported to `docs/results/drift/logs/` as CSV so a reviewer can trace each criterion back to raw records.

If any criterion fails, we will report the failed run and its cause rather than tune the thresholds after the fact. The flood scenario and the decision endpoint outage are tested as well, with their results in `docs/results/flood/` and `docs/results/outage/`.

---

## 7. Implementation plan

The timeline assumes the final presentation in the last week of January 2027. Each week ends with the listed evidence committed to the repository.

| Week | Dates | Components | Evidence in the repository |
| --- | --- | --- | --- |
| 1 | 23 to 29 Nov | Repository skeleton, Docker Compose (Redis, TimescaleDB, MLflow), event schemas | `docker compose up` starts the stack; schemas with unit tests |
| 2 | 30 Nov to 6 Dec | Simulator v1: plant physics, telemetry stream, Modbus stream, YAML config, seeds | Same seed produces identical output (test); sample data in `data/samples/` |
| 3 | 7 to 13 Dec | Attack module (all four types), attack registry, control API | Notebook plotting each attack in both streams |
| 4 | 14 to 20 Dec | Ingestion: validator, deduplication, quarantine, storage; window builder | Ingestion tests with injected loss, duplicates and late events |
| 5 | 21 to 27 Dec | Offline ETL, replay tool, baselines; M1 trained (reduced pace over the holidays) | Baseline results in `docs/results/` |
| 6 | 28 Dec to 3 Jan | M2 and M3 trained, MLflow registry, model server, online trigger | **31 Dec checkpoint:** live detection running end to end from simulator to alerts |
| 7 | 4 to 10 Jan | MCP server and tools, guardrails, rule and code-only policies, feedback into the simulator | First full loop: attack, alert, action, plant reaction |
| 8 | 11 to 17 Jan | Jev and LLM agent policies, confidence escalation, operator UI with approvals | Same incident handled by all four policies |
| 9 | 18 to 24 Jan | Scenario suite, all metrics, single-stream ablations, drift and failure tests, drift monitor | Evaluation report draft in `docs/results/` |
| 10 | 25 to 31 Jan | Buffer, fixes, final report and presentation | Final tagged release |

**What we will show on 31 December:** the simulator producing both streams with all attack types, the ingestion and storage pipeline, the three trained models with baseline comparisons, and live alerts from the trigger. The decision layer is planned for January.

### Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Jev API access or cost limits | Policy comparison loses one option | Run the open NanoJev model locally, or document the gap |
| M2 multi-step predictions drift | Action simulation becomes unreliable | Shorter rollout horizon; report rollout error; try a recurrent model |
| Simulator too simple to be convincing | Results do not transfer | Compare value ranges and event rates with published SWaT statistics |
| Schedule slip | Late evaluation | Week 10 is a buffer; the decision layer can run with the code-only policy first |

---

## 8. Design decisions summary

| Decision | Reason |
| --- | --- |
| Two streams with different semantics, joined per PLC | Sensor spoofing and planned-change confusion are only visible in the combination |
| Cheap trigger, expensive decision only on alerts | Most windows are normal; calling models or APIs on every window wastes time and money |
| Labels in a separate database schema | Makes label leakage impossible by permission, not by convention |
| Split by simulation run | Rows inside a run are correlated; random splits would overstate results |
| Pluggable decision policy | Lets us compare a decision model, an LLM agent and simple code on identical incidents |
| Operator approval for safe mode | Disruptive actions need high precision; a human is the last check |

---

## 9. Repository layout and plan changes

```
.
├── docs/
│   ├── RFC Attack Detection for a Simulated Water Treatment Plant.pdf   (Milestone 1)
│   ├── milestone-2-architecture.md   (this document)
│   ├── README.md                     (documentation index)
│   ├── plan-changes.md               (dated log of changes to Section 7)
│   └── results/
├── common/           event schemas shared by all components
├── simulator/        plant physics, traffic, attacks, control API
├── ingestion/        validator, window builder
├── features/         shared feature code (online and offline)
├── models/           model server
├── training/         training scripts
├── etl/              offline ETL and replay
├── decision/         MCP server, policies, guardrails
├── ui/               backend API and operator UI
├── evaluation/       scenario suite and metrics
├── configs/          simulator and scenario YAML files
├── db/init/          database schema and roles
├── tests/
└── docker-compose.yml
```

Any significant change to this plan will be recorded in `docs/plan-changes.md` with the date, what changed and why.
