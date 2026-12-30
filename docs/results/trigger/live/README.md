# Live path

6 runs went through the whole live path: simulator, Redis, ingestion, `window_features`, trigger with the model server, `alerts` and `incidents`. Lost events and arrival jitter have their default values. **The stored alerts and incidents equal those of the offline calculation in every run.**

Written by `python -m evaluation.trigger runs` at commit `8f765e0`. All numbers are in [summary.json](summary.json).

The offline side starts from the stored raw events: it computes the features of the whole run again, the rules on addresses and setpoints with the code of the [baselines](../../baselines/README.md), the rule on the number of writes, and the scores with direct calls of the model code. Two scores within 1e-09 count as equal.

## Runs

| Run | Attack | Windows | Without models | Alerts | Incidents | False incidents | Differences |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `live-reconnaissance-seed-42` | reconnaissance | 360 | 0 | 8 | 5 | 4 | 0 |
| `live-malicious_setpoint-seed-43` | malicious setpoint | 360 | 0 | 37 | 2 | 1 | 0 |
| `live-sensor_spoofing-seed-44` | sensor spoofing | 360 | 0 | 45 | 3 | 2 | 0 |
| `live-command_flood-seed-45` | command flood | 360 | 0 | 3 | 2 | 1 | 0 |
| `live-repeated_flood-seed-47` | command flood, command flood | 360 | 0 | 7 | 3 | 1 | 0 |
| `live-normal-seed-46` | none | 360 | 0 | 1 | 1 | 1 | 0 |

An incident is false if none of its alerts lies in an attack. "Without models" counts the windows for which the model server gave no answer. Offline, the models always answer and an unknown residual counts as quiet, so silence online shows up here as a difference. The runs hold 1411 windows with the intake pump on and 749 with the pump off.

## Attacks

The time runs from the start of the attack to the end of the first window with an alert. The window closes 5 s after its end.

| Attack | PLC | Length | Time to detect | Inputs that fired |
| --- | --- | --- | --- | --- |
| reconnaissance | PLC-3 | 1.5 min | 17 s | `m1`, `unknown_source` |
| malicious setpoint | PLC-2 | 17.5 min | 1 s | `m2`, `setpoint_range` |
| sensor spoofing | PLC-2 | 20.0 min | 81 s | `m2` |
| command flood | PLC-3 | 0.5 min | 12 s | `m1`, `unknown_source`, `write_count` |
| command flood | PLC-2 | 1.4 min | 26 s | `m1`, `write_count` |
| command flood | PLC-2 | 0.5 min | 3 s | `write_count` |

## All runs together

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trigger, as stored | 3/3 (12 s) | 1/1 (1 s) | 1/1 (17 s) | 1/1 (81 s) | 1.00 | 0.38 | 13.3 | 0.19% |
| Static rules alone | 3/3 (12 s) | 1/1 (1 s) | 1/1 (17 s) | 0/1 | 0.83 | 1.00 | 0.0 | 0.00% |

These runs are short, so their false alarms per day say little. The [rates on whole days](../README.md) count.

## Time per window

From the question for new windows to the last statement before the commit, over 2160 windows: median **19.0 ms**, 99% below 24.1 ms, longest **83.7 ms**. The plan allows 100 ms.
