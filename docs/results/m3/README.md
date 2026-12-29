# M3: attack classifier

On `trial`, M3 reaches a macro F1 of **0.961** per window. Simple rules reach **0.961** in the better of two forms: about equal. Macro F1 is the mean of the F1 values of the five classes, so a rare class counts as much as normal operation. A difference below 0.005 counts as about equal. M3 gives a probability for each class, the rules give none.

**Known limits, from trials before the build.** M3 follows a spoofing attack for about 20 minutes after the setpoint change: in 8 attacks of 60 minutes at PLC-3 (seeds 61 to 68), it called none of the 640 windows from the 40th on spoofing, although M2 flagged all of them. M3 calls slow floods normal: it found none of 120 floods with about 4 to 9 writes per window (seeds 51 to 70), but the rule on the number of writes finds them.

- **All splits.** On `validation`: M3 0.944, the rules 0.939, the majority class 0.199 (M3 is better). On `validation_known_source`: M3 0.945, the rules 0.935, the majority class 0.199 (M3 is better). On `trial`: M3 0.961, the rules 0.961, the majority class 0.199 (about equal). In `validation_known_source`, scans and floods come from the address of the HMI. `trial` has 19 days.
- **Classes on `trial`, next to the better form of the rules for each class.** M3 is better: `malicious_setpoint`. About equal: `normal`, `reconnaissance`, `command_flood`. The rules are better: `sensor_spoofing`. The lowest F1 of M3 is that of `sensor_spoofing`: 0.809 (precision 0.820, recall 0.798). Precision is the share of right windows among those that M3 gives a class. Recall is the share of the true windows of a class that M3 finds. F1 is their harmonic mean.
- **Alarms with an attack on `trial`: 93.** M3 gives the right class to 87 in the first window, 88 after 2 more windows and 93 at the end. For the second form of the rules it is 88 in the first window, 88 after 2 more windows and 93 at the end.
- **False alarms on `trial`: 69.** M3 calls an attack: 2 in the first window, 2 after 2 more windows and 3 at the end. For the second form of the rules it is 2 in the first window, 2 after 2 more windows and 4 at the end.
- **Normal windows of `trial` called an attack.** M3 234, the rules 1108, their second form 124.
- **Spoofing on `trial`, per PLC.** `train` has spoofing at PLC-2 only. At PLC-2, M3 finds 0.67 of the 683 windows and names 14 of 18 flagged attacks in their first flagged window (19 attacks). At PLC-3, M3 finds 0.93 of the 657 windows and names 17 of 18 flagged attacks in their first flagged window (19 attacks).
- **What the inputs add.** On `trial`, macro F1 is 0.961 with all inputs of M3, 0.821 with `Modbus-only (+ raw setpoints)` and 0.388 with `Telemetry-only (raw sensors)`. Input sets whose macro F1 is at least 0.005 above that of `Fused + M2 (published)`: On `validation`: none. On `validation_known_source`: none. On `trial`: none.
- **Probabilities.** Groups of flagged windows on `trial` whose mean probability and real share of attacks differ by more than 0.1: 0.05 to 0.2 (mean 0.122, real 0.255), 0.5 to 0.8 (mean 0.687, real 0.814).
- **Nothing was chosen on `trial`.** It only compared the two finished versions of M3. The design comes from trials on seeds 41 to 80. The test seeds 26 to 35 are not used.

Written by `python -m training.m3`. All numbers are in [summary.json](summary.json). MLflow run: `8c6774293ff248618dcf38004fd9e117`, experiment `m3`.

- `train`: seeds 1 to 20, 172800 rows, built at commit `e451877`
- `sweep`: seeds 101 to 108, 69120 rows, built at commit `8e09cf9`
- `validation`: seeds 21 to 25, 43200 rows, built at commit `e451877`
- `validation_known_source`: seeds 21 to 25, 43200 rows, built at commit `e451877`
- `trial`: seeds 81 to 99, 164160 rows, built at commit `8e09cf9`

## Windows

A window has the class with the highest probability. It is flagged if a static rule, M1 or M2 raises an alarm. "Named at first" counts the attacks to which M3 gives the right class in their first flagged window. Log-loss is the mean of minus the logarithm of the probability of the true class, so a sure mistake costs a lot. The Brier score is the mean squared distance between the probabilities and the truth. Both are 0 for a perfect model.

| Split | Majority class | Macro F1 of M3 | Flagged: macro F1 | Flagged: log-loss | Flagged: Brier | Named at first | Normal windows called an attack |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `validation` | 0.199 | 0.944 | 0.975 | 0.087 | 0.042 | 19/20 (20 total) | 55 (8 settling, 0 maintenance) |
| `validation_known_source` | 0.199 | 0.945 | 0.976 | 0.087 | 0.043 | 19/20 (20 total) | 54 (6 settling, 0 maintenance) |
| `trial` | 0.199 | 0.961 | 0.981 | 0.126 | 0.064 | 88/93 (95 total) | 234 (59 settling, 13 maintenance) |

F1 per class, next to the rules:

| Split |  | Macro F1 | normal | reconnaissance | malicious_setpoint | sensor_spoofing | command_flood | Normal windows called an attack |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `validation` | M3 | 0.944 | 0.999 | 1.000 | 0.987 | 0.735 | 1.000 | 55 |
| `validation` | Rules | 0.846 | 0.994 | 1.000 | 0.896 | 0.339 | 1.000 | 436 |
| `validation` | Rules, second form | 0.939 | 0.999 | 1.000 | 0.896 | 0.801 | 1.000 | 16 |
| `validation_known_source` | M3 | 0.945 | 0.999 | 1.000 | 0.987 | 0.737 | 1.000 | 54 |
| `validation_known_source` | Rules | 0.845 | 0.994 | 1.000 | 0.896 | 0.334 | 1.000 | 440 |
| `validation_known_source` | Rules, second form | 0.935 | 0.999 | 1.000 | 0.896 | 0.781 | 1.000 | 20 |
| `trial` | M3 | 0.961 | 0.998 | 1.000 | 0.999 | 0.809 | 1.000 | 234 |
| `trial` | Rules | 0.918 | 0.996 | 1.000 | 0.988 | 0.607 | 1.000 | 1108 |
| `trial` | Rules, second form | 0.961 | 0.999 | 1.000 | 0.988 | 0.818 | 1.000 | 124 |

The rules, in this order: more writes than in any attack-free window of `train` are a flood. Commands for more registers than in any of these windows are a scan. A setpoint outside the operator range is a malicious setpoint. An alarm of M2 is spoofing. Anything else is normal. The threshold of M2 was chosen on `validation`, so the rules can look better there than on new days.

In the second form, an alarm of M2 counts only if a setpoint of the PLC changed at most 30 windows ago. No spoofing attack of `train` held its setpoint for longer.

M3 per class on `trial`:

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| normal | 0.998 | 0.999 | 0.998 | 161885 |
| reconnaissance | 1.000 | 1.000 | 1.000 | 56 |
| malicious_setpoint | 1.000 | 0.999 | 0.999 | 826 |
| sensor_spoofing | 0.820 | 0.798 | 0.809 | 1340 |
| command_flood | 1.000 | 1.000 | 1.000 | 53 |

Confusion matrix of M3 on `trial` (rows: true, columns: predicted):

|  | normal | reconnaissance | malicious_setpoint | sensor_spoofing | command_flood |
| --- | --- | --- | --- | --- | --- |
| normal | 161651 | 0 | 0 | 234 | 0 |
| reconnaissance | 0 | 56 | 0 | 0 | 0 |
| malicious_setpoint | 1 | 0 | 825 | 0 | 0 |
| sensor_spoofing | 271 | 0 | 0 | 1069 | 0 |
| command_flood | 0 | 0 | 0 | 0 | 53 |

![M3 confusion matrix on trial](confusion-matrix.png)

## Alarms on `trial`

An alarm is a group of flagged windows, as [metrics.py](../../../evaluation/metrics.py) defines it. M3 and the second form of the rules are asked at three moments, each time about the flagged windows so far. M3 takes the window with the lowest probability of normal. The rules take the most frequent attack class. The true class is the most frequent attack type of all its flagged windows, or normal for a false alarm.

|  | First window | 2 windows later | End |
| --- | --- | --- | --- |
| M3: attack alarms with the right class (93) | 87 | 88 | 93 |
| Rules, second form: attack alarms with the right class (93) | 88 | 88 | 93 |
| M3: false alarms called an attack (69) | 2 | 2 | 3 |
| Rules, second form: false alarms called an attack (69) | 2 | 2 | 4 |

## Reliability on `trial`

Flagged windows in groups by their probability of an attack, which is 1 minus the probability of normal. The windows of one attack are not independent, so the groups hold less evidence than their numbers suggest.

| Probability of an attack | Windows | Mean probability | Real share of attacks |
| --- | --- | --- | --- |
| 0 to 0.05 | 1029 | 0.010 | 0.000 |
| 0.05 to 0.2 | 47 | 0.122 | 0.255 |
| 0.2 to 0.5 | 27 | 0.380 | 0.296 |
| 0.5 to 0.8 | 318 | 0.687 | 0.814 |
| 0.8 to 0.95 | 795 | 0.884 | 0.967 |
| 0.95 to 1 | 953 | 0.988 | 1.000 |

## Spoofing windows that M3 misses on `trial`

| PLC | All windows | 30 windows or more after the setpoint change, before it is put back |
| --- | --- | --- |
| PLC-2 | 222 of 683 | 0 of 0 |
| PLC-3 | 49 of 657 | 1 of 68 |

These attacks last at most 20 minutes, so the last column covers at most windows 30 to 39 after the change. At PLC-2, every attack put the setpoint back within 15 minutes, so there is no such window (0 of 0).

## Feature importance on `validation` (permutation macro F1 drop)

| Feature | Mean macro F1 drop |
| --- | --- |
| `writes` | 0.2016 |
| `sp_out_of_range` | 0.1609 |
| `m2_alarm_norm` | 0.1580 |
| `windows_since_change` | 0.1154 |
| `reads` | 0.0975 |
| `registers` | 0.0735 |
| `sensor_out_of_reach` | 0.0249 |
| `write_gap_min_s` | 0.0031 |
| `in_maintenance` | 0.0012 |
| `new_source_registers` | 0.0000 |
| `safe_mode` | 0.0000 |
| `safe_mode_any` | 0.0000 |
| `exceptions` | -0.0004 |
| `unplanned_writes` | -0.0004 |

## Five-way stream ablation

Note: `Modbus-only` and `Telemetry-only` use raw stream columns (setpoints or sensors) without the context flags. `Modbus-only` also has `windows_since_change`, because it comes from the setpoints alone. `Fused (no M1/M2)` and `Fused + M2 (published)` use PLC-agnostic inputs. In brackets: macro F1 and log-loss on flagged windows.

| Feature set | `validation` | `validation_known_source` | `trial` |
| --- | --- | --- | --- |
| Modbus-only (+ raw setpoints) | 0.808 (0.809/0.453) | 0.827 (0.852/0.420) | 0.821 (0.784/1.120) |
| Telemetry-only (raw sensors) | 0.398 (0.371/0.560) | 0.402 (0.376/0.491) | 0.388 (0.319/1.405) |
| Fused (no M1/M2) | 0.796 (0.770/0.278) | 0.796 (0.771/0.277) | 0.799 (0.737/0.529) |
| Fused + M2 (published) | 0.944 (0.975/0.087) | 0.945 (0.976/0.087) | 0.961 (0.981/0.126) |
| Fused + M1 + M2 | 0.941 (0.975/0.091) | 0.942 (0.976/0.093) | 0.961 (0.979/0.117) |

## Spread over resampled training days

The 20 days of `train` are drawn again with replacement, once for each of 5 random states. The M2 residuals stay fixed, so this is the spread of M3 only. They are out-of-fold (OOF): those of a day come from an M2 that has not learned from this day. "Attacks named" counts as in [Windows](#windows).

| Random state | Macro F1 on `validation` | Macro F1 on `trial` | Spoofing at PLC-2 on `trial`: recall (attacks named) | Spoofing at PLC-3 on `trial`: recall (attacks named) |
| --- | --- | --- | --- | --- |
| 0 | 0.933 | 0.960 | 0.67 (13/18) | 0.93 (17/18) |
| 1 | 0.944 | 0.960 | 0.67 (15/18) | 0.93 (17/18) |
| 2 | 0.940 | 0.960 | 0.66 (15/18) | 0.93 (18/18) |
| 3 | 0.940 | 0.958 | 0.67 (15/18) | 0.93 (17/18) |
| 4 | 0.936 | 0.959 | 0.66 (12/18) | 0.91 (15/18) |

## Model

- `HistGradientBoostingClassifier` (`max_iter=200`, `learning_rate=0.05`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=0`) with the fourth root of the inverse class frequency as weight, followed by temperature scaling (`T = 2.081`) on the flagged rows of `train`. Temperature scaling divides the logarithms of the probabilities by one number T: above 1 it makes them less sure, and the most likely class stays the same.
- Features (14): `reads`, `writes`, `exceptions`, `registers`, `new_source_registers`, `write_gap_min_s`, `unplanned_writes`, `in_maintenance`, `safe_mode`, `safe_mode_any`, `sp_out_of_range`, `sensor_out_of_reach`, `windows_since_change`, `m2_alarm_norm`. The [brief](../../briefs/m3-attack-classifier.md) explains them.
- M2 residual scales come from the 90th percentile of `attack_free(train)` 5-fold GroupKFold OOF residuals, capped at 12.0. M3 never trains on `sweep` rows directly, though M2 uses `sweep`.
- Scoring the newest 3-PLC window from the rows of the last 41 windows takes 5.2 ms for M3 alone (max 8.0 ms) and 18.0 ms for M1 + M2 + M3 combined (max 24.2 ms). The plan allows 100 ms.
