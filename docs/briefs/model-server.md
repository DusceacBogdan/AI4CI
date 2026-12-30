# Brief: model server

M1, M2 and M3 are registered in MLflow, and a FastAPI service loads the champions and answers with their scores. Plan sections: 3.3, 4.1, 5.3 and 5.4 of the [architecture document](../milestone-2-architecture.md).

The **registry** is the part of MLflow that keeps numbered versions of a model. An **alias** is a movable name for one version. `champion` is the version in use, `challenger` the candidate to replace it.

## Checked before the design

- Client 2.22 and server 2.19 work together for `get_registered_model`, `create_registered_model`, `create_model_version`, `get_model_version`, `search_model_versions`, setting and deleting an alias, tags, and the download of a file. Creating a version returns at once with `await_creation_for=0`.
- **`search_registered_models` does not work with this pair.** It returns an empty list and no error, also for a model that exists. `search_model_versions` returns versions without their aliases. So the code reads aliases only with `get_registered_model`. The file store that the unit tests use does not have this fault, so one test runs against the real server.
- On 150 random windows of one `validation` day, the last 5 windows give the same M2 score as the whole day, and the last 41 windows the same M3 probabilities. The difference is exactly 0. With 40 windows M3 differs by up to 0.003. With 4 windows M2 has no score.
- 41 windows of 3 PLCs are 120 kB of JSON.
- An empty window of `FeatureBuilder` shows which features can be missing: the sensors, the pump and `telemetry_age_s`. All others always have a value.

## Registry

`training/registry.py`, two commands:

```bash
python -m training.registry register [m1 m2 m3]                # without names: all three
python -m training.registry promote m1 [m2 m3] --reason TEXT
```

The registered models are called `m1`, `m2` and `m3`. A version points to the training run that made it.

**`register`** takes the run id from `docs/results/<model>/summary.json`, the published model.

1. The run must be finished, and the server must accept its model file (see [Loading](#server)). A file that the server would refuse is not registered.
2. Without a champion, the version becomes challenger. With a champion, the run must beat it on the validation runs. Otherwise nothing is registered, and the command says so with both results.
3. A run that is registered already gets no second version. So the command can be repeated, also after it was interrupted.

"Beats" means strictly better in the first number that differs:

| Model | Compared on the validation runs |
| --- | --- |
| M1 | attacks detected on `validation` and `validation_known_source` together, then fewer false alarms on both |
| M2 | recall of spoofing on `validation`, then fewer false alarms there |
| M3 | macro F1 on `validation` |

Both runs must have the same validation seeds, otherwise the command is an error. The git commit of the snapshots is not compared: after a rebuild of the snapshots, no new model could be compared with the champion.

These numbers are metrics of the MLflow runs already. A small lead can be chance: the validation runs hold 20 attacks. The check on the test set before a promotion covers that. The comparison of M2 does not include the errors of its rollouts.

**`promote`** moves `champion` to the challenger and removes the alias `challenger`. With several models, it checks all of them before it moves the first alias, because M2 and M3 belong together. The older version stays in the registry. The person who promotes has checked the model on the test set and says so in `--reason`. The reason must not be empty and is stored as a tag of the version. Without a challenger, the command is an error.

**First champions.** The published models become the first champions without a check on the test set. The user decided this on 2026-12-30, and [plan-changes.md](../plan-changes.md) logs it. It covers only the first champion of each model: M1 run `7252aa63`, M2 run `f2d07524`, M3 run `8c677429`. The reason is stored with each version. Until the final check, the evidence for them comes from the validation and trial days only.

## Server

`python -m models [--port 8020]`, on 127.0.0.1 only, like the control API of the simulator. It connects to MLflow and to nothing else, so it needs no database role and cannot see a label.

**Who sends the rows.** The caller sends them, the server keeps no state. The trigger holds the latest windows anyway, a request can be repeated with the same result, and the server needs no database password. A caller that reads `window_features` can pass the columns on as they are.

| Endpoint | Models | Rows needed | Answer for the newest window |
| --- | --- | --- | --- |
| `POST /score` | M1, M2 | last 5 windows | M1 score per PLC, M2 residual per sensor, thresholds |
| `POST /classify` | M2, M3 | last 41 windows | probabilities of all five classes per PLC |
| `GET /models` | | | versions in use |
| `POST /reload` | | | versions in use after loading the champions again |

`/score` is for every window, `/classify` for windows with an alert, as in the plan. The body is the same for both:

```json
{"feature_version": 1, "from_run_start": false,
 "rows": [{"window_start": "2026-12-01T08:00:00Z", "plc_id": "PLC-1", "features": {"reads": 15, "...": 0}}]}
```

```json
{"window_start": "2026-12-01T08:20:00Z", "model_versions": {"m1": 1, "m2": 1},
 "m1_scores": {"PLC-1": 0.41, "PLC-2": 0.40, "PLC-3": 0.42},
 "m2_residuals": {"PLC-2 chlorine_mg_l": 0.003, "...": null},
 "thresholds": {"m1": 0.743, "m2": {"PLC-2 chlorine_mg_l": 0.0124, "PLC-3 pressure_bar": 0.0553}}}

{"window_start": "2026-12-01T08:20:00Z", "model_versions": {"m2": 1, "m3": 1},
 "probabilities": {"PLC-1": {"normal": 0.99, "reconnaissance": 0.0, "...": 0.0}, "PLC-2": {}, "PLC-3": {}}}
```

- **Versions.** Every answer names the versions of all models that produced it. `decisions.model_versions` can take them as they are.
- **Thresholds.** The server returns the thresholds of the model files and no alarm. A score **at the threshold or above** counts as an alarm, as in the training. Each threshold is itself the score of a validation window, so `>` would give other results. The trigger decides, because its three inputs share one false alarm limit. A threshold of `null` means that no score reaches it.
- **Too few rows.** `/score` needs 5 windows and `/classify` 41. With fewer, the caller must say `"from_run_start": true`: these are all windows since the start of the run. Otherwise the answer is an error. A caller that sends only the newest window would else get answers that look right and miss every spoofing attack.
- **Start of a run.** M1 and M3 answer from the first window on. The residuals of M2 are `null` until the run has 5 windows.
- **Lost readings.** If a sensor has no reading in a window, its residual is `null` there and in up to 4 windows after it. M3 still answers, as in training.
- **Missing window.** An error that names the window. Ingestion writes a row for every window of a run, also without any event, so a gap is a fault of the caller.
- **Refused with status 422 and one line:** another feature version, a PLC without a row in a window, a row twice, a gap, more than 41 windows, a window before 1970 or after the year 8999, a feature that is missing or unknown (so also `label`), a `null` where a feature always has a value, `NaN` and infinity.

**Loading.** At the start, the server takes the champion of each model, downloads `model/<name>.joblib` of its run and loads it with `models.load()`. This runs code from the file, so no request can name a file, an address or a version. A model is refused if its file is missing or damaged, if it needs another feature version, if it was saved with another scikit-learn (it could give other scores), or if it gives no score for an empty window. If a champion is missing or refused, the server does not start.

**One after the other.** The server works on one scoring request at a time. In parallel threads the requests slowed each other down: with 4 callers, the median of `/score` was 84 ms, and one after the other it is 52 ms. `/reload` runs next to them.

**Reload.** `/reload` loads all three champions first and then replaces the three together. If anything fails, all models already loaded stay in use, and the answer has status 503 with one line that names the reason. A mix of old and new models is never served, because M3 depends on the scores of M2. A request that runs during a reload finishes with the models it began with.

**Known limits**

- MLflow has no login in this project. Whoever can write to it can make the server run code. So `docker-compose.yml` publishes the ports of MLflow, Redis and TimescaleDB on 127.0.0.1 only. Every program of the same machine can still use them.
- `/reload` has no login either. It can only load what the registry holds.
- M3 is trained with the residuals of one M2. After a new M2 is promoted, M3 must be trained again. Nothing checks this.
- If MLflow is down, a running server goes on, but a new one does not start.

## Left out

- M2 rollouts. The plan needs them for `simulate_actions` in the decision layer, which does not exist yet.
- Scores for more than the newest window, a batch endpoint, a login, and a container for the server.
- The trigger, its common thresholds and the tables `alerts` and `incidents`.

## Code

| File | Content |
| --- | --- |
| `models/registry.py` | Address and errors of MLflow (moved from `training/command.py`, which uses it from here), aliases, and loading of the champions |
| `models/server.py` | Request check and endpoints, `create_app()` |
| `models/__main__.py` | Command line |
| `training/registry.py` | `register` and `promote` |
| `evaluation/model_server.py` | Compares a running server with direct calls and measures it, writes `docs/results/model-server/` |
| `tests/test_model_server.py` | Tests with small models in a file store, and one with the real MLflow |

CI starts MLflow too, so that the last test runs there. That test uses its own model names and deletes them, so it can run next to other sessions.

## Acceptance checks

1. **Same answers.** On rows of simulated runs, each answer equals the direct call of `m1.score`, `m2.score` and `m3.predict_proba` on the same rows, exactly. Holds with the intake pump on and off, in safe mode, in a maintenance window, during each attack type, with lost telemetry (`null` in the row), and in the first windows of a run. Catches rows in another order than the names in the answer, a missing value turned into 0, and M3 without M2.
2. **Enough rows.** On `validation`, the answers from the last 5 and 41 windows equal those of the model code on whole days, within 1e-9. Covers normal operation, pump on and off, and every attack window. Catches a limit that is one window too small.
3. **Too few rows are no silent answer.** 4 windows for `/score` and 40 for `/classify` are refused, and accepted with `from_run_start`. Then the M2 residuals are `null` and M1 and M3 answer. Holds with the pump on and off. Catches a server that scores a single window as normal.
4. **Bad rows are refused.** Each case in the list above gives status 422 and one line. The rows may come in any order. Holds for windows in safe mode and with lost telemetry, which are not bad rows. Catches a missing feature that counts as a missing reading, and a label that passes.
5. **Versions.** After a promotion and a reload, the answers name the new versions and have the new scores. If a reload happens in the middle of a request, the answer has the old scores and the old versions. Checked for `/score` and `/classify`. Two reloads at once end with the newer models. Catches versions that are read again at the end of a request, and M2 and M3 from different reloads.
6. **Failed reload.** With a champion of another feature version, a damaged file, a file that gives no score, a missing champion, or MLflow down, `/reload` gives 503, and scores and versions of all three models stay the same, also if only the last model fails. The same faults at the start end the process with one line and exit code 2. Catches a server that replaces the models one by one.
7. **Registration.** The first version becomes challenger, not champion. A run that is equal or worse is not registered, a better one is. The champion does not move without `promote`. Repeating a command, or continuing after an error between two steps, gives no second version. Runs of another model, unfinished or deleted runs, runs with other validation days, and files that the server refuses are errors. `promote` with several models moves all or none. Checked for the criteria of each of the three models, for M1 also with more detections and more false alarms. Catches a comparison in the wrong direction.
8. **Real MLflow.** Registering, promoting and loading work against the server of `docker-compose.yml`, and the test deletes its registered models and files. An empty, deleted experiment entry stays, because MLflow has no request to remove it. Catches the use of `search_registered_models`.
9. **No secrets.** With a fake password in `MLFLOW_TRACKING_URI`, `MLFLOW_REGISTRY_URI` or `MLFLOW_TRACKING_PASSWORD`, no output of the server, of an answer or of the commands shows it, on success and on failure. Catches a library message in the answer of `/reload`.
10. **Only the registry.** A path, an address or a version in a request changes nothing or is refused. The server listens on 127.0.0.1 only. Importing `models.server` loads no code of `training`, `evaluation`, `etl` or `simulator`. Catches a parameter that reaches `joblib.load`.
11. **Latency.** Through HTTP, on this machine, the longest `/score` stays under 100 ms over at least 500 windows of `validation`, with the pump on and off and in attacks. `/classify` is measured too. Catches a server that is slow because of threads or of its request check.
