# Live path

5 runs went through the whole live path: simulator, Redis, ingestion, `window_features`, trigger with the model server, `alerts` and `incidents`. Lost events and arrival jitter have their default values. **The stored alerts and incidents equal those of the offline calculation in every run.**

Written by `python -m evaluation.trigger runs` at commit `b930cae` with uncommitted changes. All numbers are in [summary.json](summary.json).

The offline side starts from the stored raw events: it computes the features of the whole run again, the two rules with the code of the [baselines](../../baselines/README.md), and the scores with direct calls of the model code. Two scores within 1e-09 count as equal.

## Runs

| Run | Attack | Windows | Without models | Alerts | Incidents | False incidents | Differences |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `live1-reconnaissance` | reconnaissance | 360 | 0 | 6 | 3 | 2 | 0 |
| `live1-malicious_setpoint` | malicious setpoint | 360 | 0 | 52 | 3 | 2 | 0 |
| `live1-sensor_spoofing` | sensor spoofing | 360 | 0 | 31 | 3 | 2 | 0 |
| `live1-command_flood` | command flood | 360 | 0 | 6 | 3 | 2 | 0 |
| `live1-normal` | none | 360 | 0 | 2 | 2 | 2 | 0 |

An incident is false if none of its alerts lies in an attack. "Without models" counts the windows for which the model server gave no answer. The runs hold 1110 windows with the intake pump on and 690 with the pump off.

## Attacks

The time runs from the start of the attack to the end of the first window with an alert. The window closes 5 s after its end.

| Attack | PLC | Length | Time to detect | Inputs that fired |
| --- | --- | --- | --- | --- |
| reconnaissance | PLC-3 | 1.5 min | 18 s | `m1`, `unknown_source` |
| malicious setpoint | PLC-2 | 24.7 min | 10 s | `m2`, `setpoint_range` |
| sensor spoofing | PLC-2 | 19.8 min | 90 s | `m2` |
| command flood | PLC-3 | 1.5 min | 18 s | `m1`, `unknown_source` |

## All runs together

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trigger, as stored | 1/1 (18 s) | 1/1 (10 s) | 1/1 (18 s) | 1/1 (90 s) | 1.00 | 0.29 | 16.0 | 0.19% |
| Static rules alone | 1/1 (18 s) | 1/1 (10 s) | 1/1 (18 s) | 0/1 | 0.75 | 1.00 | 0.0 | 0.00% |

## Time per window

From reading a window to the last statement before the commit, over 1800 windows: median **16.8 ms**, 99% below 24.4 ms, longest **44.1 ms**. The plan allows 100 ms.
