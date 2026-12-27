# M1: network anomaly detector

With a threshold for at most 3 false alarms per simulated day, M1 detects 11 of 20 attacks on `validation`, at 2.6 false alarms per day. The simple rule "any command from an unknown address" detects 10, at 0.0, and the static rules of the plan detect 8, at 0.0.

Where reconnaissance and flood come from the address of the HMI, M1 detects 11 of 20 at 2.8 false alarms per day, the address rule 0 at 0.0 and the rules of the plan 4 at 0.0.

- **The numbers are optimistic.** The threshold was chosen on the same validation runs. In trials on 20 other days (seeds 41 to 60), it gave 3.0 to 3.4 false alarms per day, depending on the random state. The test runs are not used yet.
- **The false alarms are measured once, not twice.** Both validation splits have the same normal traffic.
- **M1 does not see written values.** To it, a malicious setpoint and the write of a spoofing attack look like an ordinary operator write. Finding them is the job of M2.

Written by `python -m training.m1`. All numbers are in [summary.json](summary.json). MLflow run: `7252aa633cad45179bdb98734ea58460`, experiment `m1`.

- `train`: seeds 1 to 20, 172800 rows, built at commit `e451877`
- `validation`: seeds 21 to 25, 43200 rows, built at commit `e451877`
- `validation_known_source`: seeds 21 to 25, 43200 rows, built at commit `e451877`

## Next to the static rules

Per attack type: attacks detected, and in brackets the median time from the start of the attack to the end of the first flagged window. Online, every detection comes 5 s later, because a window closes 5 s after its end. An alarm that starts up to 5 minutes before an attack counts as true if the attack is flagged too. The [baselines](../baselines/README.md) explain the columns and the rules.

On `validation`:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 1/5 (6 s) | 0.55 | 0.46 | 2.6 | 0.03% |
| Plan: outside the safe band or write from an unknown address | 5/5 (19 s) | 2/5 (97 s) | 1/5 (94 s) | 0/5 | 0.40 | 1.00 | 0.0 | 0.00% |
| Any command from an unknown address | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 0/5 | 0.50 | 1.00 | 0.0 | 0.00% |

On `validation_known_source`, where reconnaissance and flood come from the address of the HMI:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 1/5 (6 s) | 0.55 | 0.44 | 2.8 | 0.04% |
| Plan: outside the safe band or write from an unknown address | 0/5 | 4/5 (79 s) | 0/5 | 0/5 | 0.20 | 1.00 | 0.0 | 0.00% |
| Any command from an unknown address | 0/5 | 0/5 | 0/5 | 0/5 | 0.00 | none | 0.0 | 0.00% |

## Why at most 3 false alarms per day

The same training with random states 0 to 9, each with its own threshold: attacks detected as median (lowest to highest).

| False alarm limit | `validation` | `validation_known_source` |
| --- | --- | --- |
| 0 per day | 0 of 20 (0 to 3) | 0 of 20 (0 to 0) |
| 1 per day | 6 of 20 (6 to 10) | 5 of 20 (4 to 5) |
| 3 per day | 11 of 20 (11 to 11) | 11 of 20 (11 to 11) |
| 10 per day | 11 of 20 (11 to 11) | 11 of 20 (11 to 11) |

With a limit of 1 per day, the random state alone decides how many attacks M1 finds on `validation`: 6 to 10. With 3 per day the number is 11. The trained model has random state 0, which was fixed in advance.

The cause: a tree cannot tell how far a value lies outside the range it saw in training. So a scan gets almost the same score as a rare normal window, and small differences between the trees decide which of the two is higher. Of the 14 flagged normal windows on `validation`, 9 lie in a planned maintenance window.

## Recall at other false alarm limits

Every threshold comes from `validation`: searching down from the highest score, it is the last one before the limit is first exceeded. The same threshold is applied to `validation_known_source`, so its false alarms can exceed the limit.

On `validation`:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1, at most 0 per day | 1/5 (48 s) | 0/5 | 0/5 | 0/5 | 0.05 | 1.00 | 0.0 | 0.00% |
| M1, at most 1 per day | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 0/5 | 0.50 | 0.71 | 0.8 | 0.01% |
| M1, at most 3 per day | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 1/5 (6 s) | 0.55 | 0.46 | 2.6 | 0.03% |
| M1, at most 10 per day | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 1/5 (6 s) | 0.55 | 0.19 | 9.6 | 0.12% |

On `validation_known_source`:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1, at most 0 per day | 0/5 | 0/5 | 0/5 | 0/5 | 0.00 | none | 0.0 | 0.00% |
| M1, at most 1 per day | 4/5 (20 s) | 0/5 | 0/5 | 0/5 | 0.20 | 0.44 | 1.0 | 0.01% |
| M1, at most 3 per day | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 1/5 (6 s) | 0.55 | 0.44 | 2.8 | 0.04% |
| M1, at most 10 per day | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 1/5 (6 s) | 0.55 | 0.18 | 9.8 | 0.12% |

## Score over one validation day

![M1 score over one day](score-one-day.png)

## Model

- Isolation Forest, 100 trees, every tree sees all 170392 attack-free rows of `train`. One model for all PLCs.
- Features: `reads`, `writes_single`, `writes_multiple`, `exceptions`, `sources`, `registers`, `new_source_registers`, `write_gap_min_s`, `unplanned_writes`.
- The features and the number of rows per tree were chosen in trials on seeds 41 to 56, which belong to no split.
- Threshold: 0.7434 (a higher score is more unusual).
- Scoring the three rows of one window takes 3.9 ms (median of 200 windows, longest 9.8 ms). The plan allows 100 ms per window for the whole trigger.
- The model file holds the model, the feature names in order, the feature version, the threshold and the scikit-learn version.
