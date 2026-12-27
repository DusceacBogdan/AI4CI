# Baselines

Written by `python -m evaluation.baselines`. All numbers are in [summary.json](summary.json).

- `train`: seeds 1 to 20, 172800 rows, built at commit `e451877`
- `validation`: seeds 21 to 25, 43200 rows, built at commit `e451877`
- `validation_known_source`: seeds 21 to 25, 43200 rows, built at commit `e451877`

## Static rules (baseline of the trigger and M1)

Per attack type: attacks detected, and in brackets the median time from the start of the attack to the end of the first flagged window. An alarm is a group of flagged windows with at most 5 minutes between them. It is false if none of its flagged windows belongs to an attack. So an alarm that starts up to 5 minutes before an attack counts as true if the attack is flagged too. [metrics.py](../../../evaluation/metrics.py) has the exact rules. Online, every detection comes 5 s later, because a window closes 5 s after its end.

On `validation`:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Plan: outside the safe band or write from an unknown address | 5/5 (19 s) | 2/5 (97 s) | 1/5 (94 s) | 0/5 | 0.40 | 1.00 | 0.0 | 0.00% |
| Outside the safe band only | 0/5 | 2/5 (97 s) | 0/5 | 0/5 | 0.10 | 1.00 | 0.0 | 0.00% |
| Write from an unknown address only | 5/5 (19 s) | 0/5 | 1/5 (94 s) | 0/5 | 0.30 | 1.00 | 0.0 | 0.00% |
| Any command from an unknown address | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 0/5 | 0.50 | 1.00 | 0.0 | 0.00% |
| Setpoint in force outside the operator range | 0/5 | 4/5 (21 s) | 0/5 | 0/5 | 0.20 | 1.00 | 0.0 | 0.00% |

On `validation_known_source`, where reconnaissance and flood come from the address of the HMI:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Plan: outside the safe band or write from an unknown address | 0/5 | 4/5 (79 s) | 0/5 | 0/5 | 0.20 | 1.00 | 0.0 | 0.00% |
| Outside the safe band only | 0/5 | 4/5 (79 s) | 0/5 | 0/5 | 0.20 | 1.00 | 0.0 | 0.00% |
| Write from an unknown address only | 0/5 | 0/5 | 0/5 | 0/5 | 0.00 | none | 0.0 | 0.00% |
| Any command from an unknown address | 0/5 | 0/5 | 0/5 | 0/5 | 0.00 | none | 0.0 | 0.00% |
| Setpoint in force outside the operator range | 0/5 | 4/5 (21 s) | 0/5 | 0/5 | 0.20 | 1.00 | 0.0 | 0.00% |

- The features hold no count of writes from unknown addresses. The rule flags a window that has a write and a command from an unknown address. So a scan counts as detected when someone else writes to the same PLC in the same window. A rule on the writes themselves would find no scan, because scans only read.
- The rule for the setpoint in force needs the ranges in which operators work. It covers the five registers that have one, not the pump modes. It misses an attack whose write was lost on the way to the log.
- Compare the detectors within one table, not across the two. The attack times are the same in both, but the drawn targets and setpoint values are not.
- Both validation splits have the same normal traffic. So the second one is no independent measurement of the false alarms.
- Safe bands exist per stage. The pressure at the intake (PLC-1) has none.

## Persistence (baseline of M2)

The prediction for the mean of a sensor 1, 2 or 10 windows ahead is its current value. Mean absolute error on the attack-free rows of `validation`. One window is 30 s.

| PLC | Sensor | 1 ahead | 2 ahead | 10 ahead |
| --- | --- | --- | --- | --- |
| PLC-1 | `inflow_lps` | 0.2907 | 0.5087 | 2.2661 |
| PLC-1 | `pressure_bar` | 0.0222 | 0.0354 | 0.1404 |
| PLC-2 | `chlorine_mg_l` | 0.0048 | 0.0050 | 0.0072 |
| PLC-2 | `inflow_lps` | 0.2945 | 0.5150 | 2.2649 |
| PLC-2 | `ph` | 0.0093 | 0.0093 | 0.0096 |
| PLC-3 | `outflow_lps` | 0.2462 | 0.3438 | 0.7029 |
| PLC-3 | `pressure_bar` | 0.0098 | 0.0102 | 0.0137 |
| PLC-3 | `tank_level_m` | 0.0098 | 0.0187 | 0.0907 |

## Majority class (baseline of M3)

The most frequent label of `train` is `normal`. Predicting it for every row of `validation` gives a macro F1 of **0.199** over the five classes. Confusion matrix (rows: true label, columns: prediction):

|  | normal | reconnaissance | malicious_setpoint | sensor_spoofing | command_flood |
| --- | --- | --- | --- | --- | --- |
| normal | 42791 | 0 | 0 | 0 | 0 |
| reconnaissance | 15 | 0 | 0 | 0 | 0 |
| malicious_setpoint | 196 | 0 | 0 | 0 | 0 |
| sensor_spoofing | 182 | 0 | 0 | 0 | 0 |
| command_flood | 16 | 0 | 0 | 0 | 0 |

## Not covered yet

The rule policy and the runs with one stream removed (section 6.1 of the plan) need the decision layer and all three models.
