# Brief: M3, the attack classifier

Design decisions for this work item, settled in trials before the build. Plan sections: 4.1, 5.1 to 5.4, 6.1 and 6.3 of the [architecture document](../milestone-2-architecture.md).

All trial numbers below come from ad-hoc seeds 41 to 78: 20 training days (seeds 41 to 60, `attacks.yaml`), 8 sweep days for M2 (seeds 71 to 78), 5 validation days (seeds 61 to 65, under both `attacks.yaml` and `attacks_known_source.yaml`), and 5 days with unseen PLC-3 spoofing (seeds 66 to 70, `attacks_test.yaml`). Splits `train`, `validation`, `sweep`, `trial` and `test` were not used.

## Model

M3 is a multi-class `HistGradientBoostingClassifier` (`max_iter=200`, `learning_rate=0.05`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=0`) that outputs probabilities for the five classes: `normal`, `reconnaissance`, `malicious_setpoint`, `sensor_spoofing`, `command_flood`. It trains on all rows of `train` (seeds 1 to 20) and never sees `sweep`.

### Inputs

M3 uses PLC-agnostic features from both streams plus the normalized M2 residual of the row's alarm sensor:

| Input | Source |
| --- | --- |
| `reads`, `writes_single`, `writes_multiple`, `exceptions`, `registers`, `new_source_registers`, `write_gap_min_s`, `unplanned_writes` | Modbus stream |
| `in_maintenance`, `safe_mode`, `safe_mode_any` | Context |
| `sp_out_of_range` | 1 if any setpoint in force on this row lies outside its operator range, else 0 |
| `sensor_out_of_band` | 1 if any sensor `_last` on this row lies outside its safe band, else 0 |
| `m2_alarm_norm` | M2 4-window residual of the row's alarm sensor, divided by the 90th percentile of `attack_free(train)` OOF residuals for that sensor, capped at 12.0 (`NaN` when the PLC has no alarm sensor or telemetry is missing) |

### Settled trial decisions

| Decision | Trial result |
| --- | --- |
| 5-fold run-grouped OOF M2 residuals on `train` | On `attack_free` training rows, OOF p99 for chlorine is 1.17x the in-sample p99 (`0.0055` vs `0.0047`). Scoring `train` with in-sample M2 gives artificially small normal residuals |
| PLC-agnostic features instead of `plc_id` and raw per-PLC sensor columns | `train` has spoofing on PLC-2 only. Every model with `plc_id` or raw per-PLC columns scored `0.00` window recall on unseen PLC-3 spoofing (`0/5` events). PLC-agnostic features scored `0.93` window recall (`5/5` events) |
| Cap `m2_alarm_norm` at 12.0 (in `p90` OOF units) | On PLC-2, spoofing residuals sit around 5.2x clean p99; on PLC-3 they reach 18.9x, landing in the high-residual tail where `train` only saw `malicious_setpoint` transients. Using `p90` instead of `p99` makes the scale immune to 1 to 2% lost writes in `train`, and capping at 12.0 lifts PLC-3 spoofing window recall to `0.92` |
| Drop `unknown_source_commands` and `sources` | 100% of `train` scans and floods come from unknown IPs. Keeping them dropped known-source Modbus-only macro F1 from `0.770` to `0.730`; dropping them gave `0.864` vs `0.855` on normal vs compromised-HMI splits |
| Drop `m1_score` | Adding `m1_score` did not improve PLC-3 spoofing and degraded triggered calibration (`0.771` vs `0.838` macro F1). Static rules and M1 still run in the online trigger |
| Square-root class weighting (`(max_count / class_count) ** 0.5`) with `learning_rate=0.05`, `l2_regularization=1.0` | Unweighted collapsed (`0.200` macro F1); full `balanced` (570x weight) caused 2,222 normal false positives (`0.783` macro F1). Square-root weighting gave `0.864` macro F1 and converged across all caps |
| 1-parameter OOF temperature scaling ($T > 0$) on triggered rows | Calibrating on all 172k rows crushed spoofing recall to `0/5`, and a 25-parameter multinomial logistic calibrator inverted `normal` and `sensor_spoofing` on `train` (seeds 1 to 20). Positive temperature scaling is strictly order-preserving and cannot flip class rankings |
| Keep post-attack settling windows in training | Excluding the 5-minute settling windows changed macro F1 by `0.001` (`0.812` vs `0.813`). Keeping all rows is simpler; results report how many normal false positives fall in settling windows and maintenance windows |

## Evaluation

- Report **all-window**, **triggered-window** (where static rules, M1 or M2 fire), and **attack-event** (first triggered window of each attack) metrics on `validation`, `validation_known_source` and `trial`.
- Compare each split against its own `majority_class(train, split)` baseline.
- Report `sensor_spoofing` recall broken down by `PLC-2` and `PLC-3` on `trial`.
- Report the 5-way stream ablation (`Modbus-only`, `Telemetry-only`, `Fused raw`, `Fused + M2`, `Fused + M1 + M2`) on `validation` and `trial`.
- Report spread across 5 bootstrapped resamples of `train` days (noting that OOF M2 residuals stay fixed across resamples).

## Code

| File | Content |
| --- | --- |
| `models/m1.py` | Serving-only `FEATURES`, `matrix()` and `score()` extracted from `training/m1.py` |
| `models/m3.py` | Serving-only `CLASSES`, `FEATURES`, `matrix()`, `predict_proba()` and `predict()` |
| `training/m3.py` | 5-fold GroupKFold OOF M2 signals, fit, calibration, ablation, evaluation, results, MLflow |
| `tests/test_m3.py` | Unit tests covering isolation, OOF leakage, plant states, generalization and CLI safety |

## Acceptance checks

1. **Serving isolation:** `models/m1.py` and `models/m3.py` do not import `training`, `evaluation`, `etl` or `simulator`. Catches accidental coupling to offline code.
2. **Schema and label safety:** `models.load()` rejects a mismatched `feature_version`, and neither `label` nor `attack_id` appears in `models/m3.py` inputs. Catches schema skew and label leakage.
3. **OOF leakage guard:** `training/m3.py` never fits M2 on a `run_id` whose rows it scores for M3 training. Catches in-sample stacking leakage.
4. **Determinism and probability contract:** Fitting twice on the same snapshots gives identical `predict_proba` arrays of shape `(N, 5)` in `CLASSES` order that sum to 1.0, across pump on/off, safe mode, maintenance windows, and lost telemetry (`readings == 0`, `NaN` M2 score) or lost writes. Catches unseeded randomness or `NaN` crashes.
5. **Generalization and wrong-implementation guards:** On synthetic or snapshot inputs, M3 classifies compromised-HMI scans/floods (`unknown_source_commands == 0`) and unseen PLC-3 spoofing (`m2_alarm_norm` on PLC-3), and shuffled labels drop macro F1 near the majority-class baseline. Catches IP-shortcut overfitting and PLC-2 memorization.
6. **Latency:** Scoring one 3-PLC window takes under 100 ms (both M3 alone and M1 + M2 + M3 combined). Catches slow per-window overhead.
7. **CLI and output safety:** `python -m training.m3` rejects MLflow URLs with embedded passwords (exit code 2, never prints the password), leaves existing `docs/results/m3/` intact on a failed run, and writes `README.md` consistent with `summary.json` (no `{`, no `| nan`, no em dashes).
8. **Results quality:** M3 beats the majority-class baseline on `validation`, `validation_known_source` and `trial`, and reports the 5-way stream ablation and PLC-2 vs PLC-3 spoofing recall honestly.
