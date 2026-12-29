# Brief: M3, the attack classifier

Design decisions for this work item, settled in trials before the build. Plan sections: 4.1, 5.1 to 5.4, 6.1 and 6.3 of the [architecture document](../milestone-2-architecture.md).

All trial numbers below come from ad-hoc seeds 41 to 78: 20 training days (seeds 41 to 60, `attacks.yaml`), 8 sweep days for M2 (seeds 71 to 78), 5 validation days (seeds 61 to 65, under both `attacks.yaml` and `attacks_known_source.yaml`), and 5 days with unseen PLC-3 spoofing (seeds 66 to 70, `attacks_test.yaml`). Official splits were not used to choose features or hyperparameters (only the calibration inversion on seeds 1 to 20 motivated replacing 25-parameter logistic calibration with 1-parameter temperature scaling).

## Second version

Two versions of M3 were built at the same time. The merged one stays the base. Parts of the other one (branch `m3-attack-classifier` of 2026-12-28, commit `5c2227e`) are added where they improve it. Every part was tested alone, and by removing it from the full set. Training was on seeds 41 to 60 and measuring on 61 to 80, then the other way round. The finalists were also trained on 2 to 4 redrawn sets of training days. `trial` was used to compare the two finished versions, not to choose a part.

The numbers are for days with spoofing at PLC-3. "Named" means: M3 gives the alarm the right class in its first window, and 2 windows later.

| | Seeds 61 to 80: first version | second | Seeds 41 to 60: first version | second |
| --- | --- | --- | --- | --- |
| Macro F1 per window | 0.904 | 0.956 | 0.902 | 0.953 |
| The same for simple rules, second form (see [Evaluation](#evaluation)) | 0.960 | 0.960 | 0.960 | 0.960 |
| Normal windows called an attack | 1856 | 312 | 1536 | 160 |
| Attack alarms named, of 99 | 96, 99 | 95, 97 | 85, 96 | 82, 87 |
| False alarms called an attack 2 windows later | 16 of 75 | 8 of 75 | 15 of 76 | 7 of 76 |
| Floods with function code 16 found | 0 of 20 | 20 of 20 | 0 of 20 | 20 of 20 |

On 2 redrawn sets of training days the second version has a macro F1 of 0.955 to 0.959 and 0.948 to 0.957, and names 92 to 95 and 81 to 83 alarms in the first window.

On seeds 41 to 60 the rules are slightly better than M3 (0.960 against 0.953), on seeds 61 to 80 the two are about equal (0.960 against 0.956). M3 adds a probability for each class, which the code-only policy needs.

**Known limits**

- **Slow floods.** M3 calls floods with about 4 to 9 writes per window normal (0 of 120 on seeds 51 to 70). The floods of `train` are much faster. The rule "more writes than in any attack-free window" finds them. The first version misses them too.
- **Setpoint change in the first window of a run.** It does not count as a change. A malicious setpoint there is named in its first window, and the next 3 windows are called normal.
- **Long spoofing.** M3 follows a spoofing attack for about 20 minutes after the setpoint change. `windows_since_change` ends at 40 windows, and no spoofing attack of `train` holds its setpoint for longer than 15 minutes. After that, a lasting gap looks like a lost write. In 8 attacks of 60 minutes at PLC-3 (seeds 61 to 68), M3 called 0 of the 640 windows from the 40th on spoofing, although M2 flagged all of them. An alarm keeps its name only because M3 takes the least normal window so far. The results page says this.

**Added**

- **`writes`** replaces `writes_single` and `writes_multiple`. Every flood of `train` has function code 6, and M3 learned the code: it called floods with code 16 normal.
- **`windows_since_change`**: windows since a setpoint in force of this PLC last changed. A spoofing attack changes a setpoint shortly before, a lost write or a slow drift does not. This part matters most. Without it, macro F1 falls to between 0.80 and 0.93.
- **`sensor_out_of_reach`** replaces `sensor_out_of_band`: the alarm sensor is clearly outside the values that setpoints from the operator range lead to. "Clearly" is a margin of 0.15 of that range. With training on seeds 41 to 60, macro F1 is 0.955 to 0.959, and 0.892 to 0.958 with the band flag. In the other direction the two are about equal. The first try was the plain distance, without a margin. Noise and the tank head push it slightly above 0 in normal operation (up to 0.147 on attack-free trial days, and above 0.15 in 1 of 57,471 rows of `train`), and M3 learned that such values are normal. It then missed real spoofing near the edge of the operator range: 0 of 86 windows right on seeds 41 to 60, against 76 of 86 with the margin.
- **Fourth root instead of square root in the class weights.** The square root names alarms early but calls many normal windows spoofing. No weights do the opposite: 66 to 90 alarms named in the first window. The fourth root keeps most of both.

**Tested and left out,** because no gain showed in both directions: the 99th percentile without a cap as residual scale, smaller trees, fewer inputs. Not tested, because the first version does without them: the flag for unknown sources and an M2 inside the file of M3.

**Kept:** temperature scaling. On flagged windows it lowers the log loss of the second version in all 8 comparisons, for example from 0.270 to 0.195.

## Model

M3 is a multi-class `HistGradientBoostingClassifier` (`max_iter=200`, `learning_rate=0.05`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=0`) that outputs probabilities for the five classes: `normal`, `reconnaissance`, `malicious_setpoint`, `sensor_spoofing`, `command_flood`. It trains on all rows of `train` (seeds 1 to 20) and never sees `sweep`.

### Inputs

M3 uses PLC-agnostic features from both streams plus the normalized M2 residual of the row's alarm sensor:

| Input | Source |
| --- | --- |
| `reads`, `writes` (all write commands, any function code), `exceptions`, `registers`, `new_source_registers`, `write_gap_min_s`, `unplanned_writes` | Modbus stream |
| `in_maintenance`, `safe_mode`, `safe_mode_any` | Context |
| `sp_out_of_range` | 1 if any setpoint in force on this row lies outside its operator range, else 0 |
| `sensor_out_of_reach` | 1 if the alarm sensor's `_mean` lies more than 0.15 range widths outside the values that setpoints from the operator range lead to, else 0. Chlorine: dose / flow, as in `models/m2.py`. Pressure: the setpoint. 0 without a reading and at PLC-1 |
| `windows_since_change` | Windows (by time, not rows) since a setpoint in force of this PLC last changed within the run, at most 40. Also 40 if there was no change. Safe mode changes setpoints in force, so it counts. The first window of a run is no change |
| `m2_alarm_norm` | M2 4-window residual of the row's alarm sensor, divided by the 90th percentile of `attack_free(train)` OOF residuals for that sensor, capped at 12.0 (`NaN` when the PLC has no alarm sensor or telemetry is missing) |

### Settled trial decisions

| Decision | Trial result |
| --- | --- |
| 5-fold run-grouped OOF M2 residuals on `train` | On `attack_free` training rows, OOF p99 for chlorine is 1.17x the in-sample p99 (`0.0055` vs `0.0047`). Scoring `train` with in-sample M2 gives artificially small normal residuals |
| PLC-agnostic features instead of `plc_id` and raw per-PLC sensor columns | `train` has spoofing on PLC-2 only. Every model with `plc_id` or raw per-PLC columns scored `0.00` window recall on unseen PLC-3 spoofing (`0/5` events). PLC-agnostic features scored `0.93` window recall (`5/5` events) |
| Cap `m2_alarm_norm` at 12.0 (in `p90` OOF units) | On PLC-2, spoofing residuals sit around 5.2x clean p99; on PLC-3 they reach 18.9x, landing in the high-residual tail where `train` only saw `malicious_setpoint` transients. Using `p90` instead of `p99` makes the scale immune to 1 to 2% lost writes in `train`, and capping at 12.0 lifts PLC-3 spoofing window recall to `0.92` |
| Drop `unknown_source_commands` and `sources` | 100% of `train` scans and floods come from unknown IPs. Keeping them dropped known-source Modbus-only macro F1 from `0.770` to `0.730`; dropping them gave `0.864` vs `0.855` on normal vs compromised-HMI splits |
| Drop `m1_score` | Keeps `models/m3.py` decoupled from M1 (only one upstream dependency, M2). Both `Fused + M2` and `Fused + M1 + M2` are reported in the 5-way ablation |
| Square-root class weighting (`(max_count / class_count) ** 0.5`, now `** 0.25`, see [Second version](#second-version)) with `learning_rate=0.05`, `l2_regularization=1.0` | Unweighted collapsed (`0.200` macro F1); full `balanced` (570x weight) caused 2,222 normal false positives (`0.783` macro F1). Square-root weighting gave `0.864` macro F1 and converged across all caps |
| 1-parameter OOF temperature scaling ($T > 0$) on triggered rows | Calibrating on all 172k rows crushed spoofing recall to `0/5`, and a 25-parameter multinomial logistic calibrator inverted `normal` and `sensor_spoofing` on `train` (seeds 1 to 20). Positive temperature scaling is strictly order-preserving and cannot flip class rankings |
| Keep post-attack settling windows in training | Excluding the 5-minute settling windows changed macro F1 by `0.001` (`0.812` vs `0.813`). Keeping all rows is simpler; results report how many normal false positives fall in settling windows and maintenance windows |

Because of `windows_since_change`, M3 needs the rows of the last 41 windows of all PLCs, or all rows since the start of the run. `predict_proba()` gets these rows and returns one row of probabilities for each. The function `since_change()` of commit `5c2227e` is reviewed and can be reused. The bounds of `sensor_out_of_reach` come from the `operator_ranges` in the artifact, not from the live registers. `safe_bands` is no longer needed in the artifact.

## Evaluation

The code for the first four points exists in `evaluation/m3.py` of commit `5c2227e`.

- Report **all-window**, **triggered-window** (where static rules, M1 or M2 fire), and **attack-event** (first triggered window of each attack) metrics on `validation`, `validation_known_source` and `trial`.
- Compare each split against its own `majority_class(train, split)` baseline.
- Report `sensor_spoofing` recall broken down by `PLC-2` and `PLC-3` on `trial`.
- Report permutation feature importance on `validation` and store it in the artifact.
- Report the 5-way stream ablation (`Modbus-only (+ raw setpoints)`, `Telemetry-only (raw sensors)`, `Fused (no M1/M2)`, `Fused + M2 (published)`, `Fused + M1 + M2`) on `validation`, `validation_known_source` and `trial`, including triggered metrics.
- Compare every split with **simple rules**, in two forms. First form: more writes than in any attack-free window of `train` is a flood, commands for more registers is a scan, a setpoint outside the operator range is a malicious setpoint, an alarm of M2 is spoofing. Second form: an alarm of M2 counts only if a setpoint changed at most as long ago as the longest spoofing attack of `train` held its setpoint.
- Report each **alarm** of `trial` at three moments: first window, 2 windows later, end. M3 takes the window with the lowest probability of normal so far. Count attack alarms with the right class and false alarms called an attack, for M3 and for the second form of the rules.
- Report the **reliability** of the probability of an attack on the flagged windows of `trial`: mean probability and real share per group.
- Report the **spoofing windows that M3 misses** per PLC, also those 30 windows or more after the setpoint change.
- A sentence of the results page that claims a direction ("better", "higher", "main weakness") is computed from the numbers, or it is left out. Differences below 0.005 in F1 are "about equal".
- Report spread across 5 bootstrapped resamples of `train` days (noting that OOF M2 residuals stay fixed across resamples).

## Code

| File | Content |
| --- | --- |
| `models/m1.py` | Serving-only `FEATURES`, `matrix()` and `score()` extracted from `training/m1.py` |
| `models/m3.py` | Serving-only `CLASSES`, `FEATURES`, `matrix()`, `predict_proba()` and `predict()` |
| `training/m3.py` | 5-fold GroupKFold OOF M2 signals, fit, calibration, ablation, evaluation, results, MLflow |
| `evaluation/m3.py` | Simple rules, alarms at three moments, reliability, missed spoofing windows |
| `tests/test_m3.py` | Unit tests covering isolation, OOF leakage, plant states, generalization and CLI safety |

## Acceptance checks

1. **Serving isolation:** Importing `models.m1` or `models.m3` in a clean subprocess never loads `training`, `evaluation`, `etl` or `simulator` (holds across all plant states). Catches transitive coupling to offline code.
2. **Schema, frozen ranges and label safety:** `models.load()` rejects a mismatched `feature_version`, neither `label`, `attack_id`, `unknown_source_commands`, `sources` nor `plc_id` appears in `models/m3.py` inputs, and `operator_ranges` are frozen in the artifact. Catches schema skew, label leakage, and live-config drift.
3. **OOF leakage and p90 scaling guard:** `oof_signals()` never fits M2 on a `run_id` whose rows it scores, passes `sweep` (not `train`) to `m2_train.fit`, and computes `p90` on `attack_free(train)` rows only (including lost-write outliers). Catches in-sample stacking leakage and wrong percentile/masking.
4. **Determinism, temperature scaling and plant states:** Fitting twice (with `trigger_flags` and `temperature > 0`) gives identical `(N, 5)` probabilities in `CLASSES` order summing to 1.0, across pump on/off, safe mode, maintenance windows, lost telemetry (`readings == 0`, `NaN` M2 score), lost writes, and missing training classes. Catches unseeded randomness, class misalignment, inverted temperature scaling, or `NaN` crashes.
5. **Generalization and wrong-implementation guards:** M3 classifies compromised-HMI scans/floods (`unknown_source_commands == 0`) and unseen PLC-3 spoofing (`m2_alarm_norm` capped at 12.0), keeps normal PLC-3 windows normal, and shuffled labels drop macro F1 near the majority-class baseline. Catches IP-shortcut overfitting, broken `m2_cap` or `m2_scales`, and PLC-2 memorization.
6. **Latency:** `scoring_time_ms()` reports under 100 ms per 3-PLC window for M3 alone and M1 + M2 + M3 combined (across normal, pump switching, and safe mode windows). Catches slow per-window overhead.
7. **CLI, secrets, rollback and README consistency:** `training/m3.py` never prints a password from `MLFLOW_TRACKING_URI` or `MLFLOW_TRACKING_PASSWORD` on success or failure, leaves existing `docs/results/m3/` intact when MLflow fails, and writes `README.md` matching every split, ablation, and importance metric in `summary.json` (no `{`, no `| nan`, no em dashes). Catches secret leaks, partial overwrites, and stale text.
8. **Results quality and feature importance:** M3 beats `majority_class` on `validation`, `validation_known_source` and `trial`, logs permutation feature importances and `temperature`, and reports `PLC-2` vs `PLC-3` spoofing recall and `Fused + M2` weaknesses honestly. Catches silent regressions or omitted explainability.
9. **All writes count the same:** the same flood gets the same class with function code 6 and 16, at every PLC, from a known address, with the pump on and off, in maintenance and in safe mode. Catches one input per function code.
10. **Time since a change:** the value is right after an operator write, after the start and the end of safe mode, with missing windows (lost events), at the border between two runs and after more than 40 windows. The last 41 windows give the same value as the whole run. Catches counting rows instead of time, a change across two runs, and a serving path that passes only the latest window.
11. **Out of reach:** 0 for every chlorine and pressure value that operator setpoints lead to, also with sensor noise and the tank head (setpoint 230 with the tank at 4.1 m, setpoint 200 at 2.4 m), with the pump on and off and in safe mode, and 0 without a reading. 1 for a dose of 180 g/h at normal flow. Catches the use of the safe bands, a missing margin, and a `NaN` that reaches the model.
12. **Alarm measures:** a hand-made alarm that starts as a false alarm and turns into an attack gets the expected class at each of the three moments. Catches asking only once, and taking the last window instead of the least normal one.
13. **Honest text:** the results page is right for made-up summaries in which M3 is better, equal and worse than the rules. Catches fixed sentences that the numbers do not support.
