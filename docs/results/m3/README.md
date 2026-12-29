# M3: attack classifier

M3 reaches **0.859** macro F1 on `validation` (majority-class baseline: 0.199), **0.860** on `validation_known_source` (baseline: 0.199), and **0.911** on `trial` (baseline: 0.199). On triggered windows of `trial`, it classifies **90/93** triggered attacks correctly at the first flagged window, with a triggered log-loss of **0.690**.

- **Unseen PLC-3 spoofing generalizes.** `train` only contains spoofing on PLC-2. Using PLC-agnostic features and a capped OOF-normalized M2 residual, M3 reaches 0.68 window recall (16/18 events) on PLC-2 spoofing and 0.92 (17/18 events) on unseen PLC-3 spoofing on `trial`.
- **Compromised known sources hold up.** Dropping `unknown_source_commands` and `sources` keeps `validation_known_source` macro F1 at 0.860 (vs 0.859 on `validation`).
- **Two streams earn their place.** Removing Modbus drops `trial` macro F1 to 0.395; removing telemetry and M2 drops it to 0.799.
- **M3 is evaluated on `trial` with nothing chosen on it.** Design decisions were settled on ad-hoc seeds 41 to 78. Test seeds 26 to 35 are not used.

Written by `python -m training.m3`. All numbers are in [summary.json](summary.json). MLflow run: `4b267ff4e3204ec8a619950396657bb5`, experiment `m3`.

- `train`: seeds 1 to 20, 172800 rows, built at commit `3e5427d`
- `sweep`: seeds 101 to 108, 69120 rows, built at commit `3e5427d`
- `validation`: seeds 21 to 25, 43200 rows, built at commit `3e5427d`
- `validation_known_source`: seeds 21 to 25, 43200 rows, built at commit `3e5427d`
- `trial`: seeds 81 to 99, 164160 rows, built at commit `3e5427d`

## Summary across splits

| Split | Baseline mF1 | Macro F1 | Triggered mF1 | Triggered log-loss | Triggered Brier | Events (1st alert) | Normal FP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `validation` | 0.199 | 0.859 | 0.683 | 0.850 | 0.491 | 18/20 | 484 (15 settle, 0 maint) |
| `validation_known_source` | 0.199 | 0.860 | 0.684 | 0.860 | 0.500 | 18/20 | 485 (17 settle, 0 maint) |
| `trial` | 0.199 | 0.911 | 0.762 | 0.690 | 0.401 | 90/93 | 1300 (89 settle, 0 maint) |

## Per-class F1 on `trial`

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| normal | 0.998 | 0.992 | 0.995 | 161885 |
| reconnaissance | 1.000 | 1.000 | 1.000 | 56 |
| malicious_setpoint | 0.973 | 0.989 | 0.981 | 826 |
| sensor_spoofing | 0.453 | 0.799 | 0.578 | 1340 |
| command_flood | 1.000 | 1.000 | 1.000 | 53 |

## Confusion matrix on `trial` (rows: true, columns: predicted)

|  | normal | reconnaissance | malicious_setpoint | sensor_spoofing | command_flood |
| --- | --- | --- | --- | --- | --- |
| normal | 160585 | 0 | 13 | 1287 | 0 |
| reconnaissance | 0 | 56 | 0 | 0 | 0 |
| malicious_setpoint | 4 | 0 | 817 | 5 | 0 |
| sensor_spoofing | 260 | 0 | 10 | 1070 | 0 |
| command_flood | 0 | 0 | 0 | 0 | 53 |

![M3 confusion matrix on trial](confusion-matrix.png)

## Five-way stream ablation

| Feature set | validation mF1 | validation_known_source mF1 | trial mF1 | trial trig log-loss |
| --- | --- | --- | --- | --- |
| Modbus-only | 0.776 | 0.787 | 0.799 | 1.167 |
| Telemetry-only | 0.408 | 0.410 | 0.395 | 1.377 |
| Fused (no M1/M2) | 0.794 | 0.795 | 0.797 | 0.667 |
| Fused + M2 (published) | 0.859 | 0.860 | 0.911 | 0.690 |
| Fused + M1 + M2 | 0.840 | 0.838 | 0.910 | 0.633 |

## Spread over resampled training days

Resampling draws the 20 days of `train` with replacement (5 random states) using the fixed OOF M2 residuals, measuring M3 training-day spread only.

| Random state | validation mF1 | trial mF1 | PLC-2 spoof | PLC-3 spoof |
| --- | --- | --- | --- | --- |
| 0 | 0.838 | 0.907 | 0.67 | 0.88 |
| 1 | 0.858 | 0.912 | 0.68 | 0.91 |
| 2 | 0.857 | 0.917 | 0.65 | 0.89 |
| 3 | 0.854 | 0.911 | 0.63 | 0.92 |
| 4 | 0.857 | 0.915 | 0.66 | 0.92 |

## Model

- `HistGradientBoostingClassifier` (`max_iter=200`, `learning_rate=0.05`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=0`) with square-root class weights, followed by 1-parameter OOF temperature scaling on triggered rows.
- Features (14): `reads`, `writes_single`, `writes_multiple`, `exceptions`, `registers`, `new_source_registers`, `write_gap_min_s`, `unplanned_writes`, `in_maintenance`, `safe_mode`, `safe_mode_any`, `sp_out_of_range`, `sensor_out_of_band`, `m2_alarm_norm`.
- M2 residual scales come from the 90th percentile of `attack_free(train)` 5-fold GroupKFold OOF residuals, capped at 12.0.
- Scoring one 3-PLC window takes 3.8 ms for M3 alone (max 6.0 ms) and 15.6 ms for M1 + M2 + M3 combined (max 22.8 ms). The plan allows 100 ms.
