# Online trigger

On `trial`, on which nothing was chosen, the trigger detects **93 of 95** attacks at **3.6** false alarms per simulated day. Its static rules alone detect 57 at 0.0. On `validation`, where the thresholds were chosen, it detects 20 of 20 at 3.0. The limit there is 3.

- **What the models add.** M2 adds spoofing: on `trial`, 36 of 38, and the rules find 0. M1 adds scans and floods from a known address: on `validation_known_source`, the trigger finds 10 of 10 of these, and the rules 0.
- **What they cost.** All false alarms come from the models. On `trial`, 57% of the alarms of the trigger belong to an attack, and 100% of those of the rules.
- **The limit holds on `validation` only.** Five days fix the rate roughly. On `trial` it is 3.6 per day, above it.
- **Repeated floods.** M1 flags a flood from a known address mainly when a pair of source and register is new. In trials (seeds 41 to 60), a second flood from the HMI at PLC-2 or PLC-3 was found in 0 to 9 of 20 runs. The candidate rule "more than 2 writes in a window" found all of them. 2 is the most in any attack-free window of `train`. The splits below hold no second flood, so the tables do not show this.

Written by `python -m evaluation.trigger choose` at commit `b930cae` with uncommitted changes. All numbers are in [summary.json](summary.json). Champions: M1 version 1, M2 version 1. The comparison with the live path is in [live](live/README.md).

- `train`: seeds 1 to 20, 172800 rows, built at commit `e451877`
- `validation`: seeds 21 to 25, 43200 rows, built at commit `e451877`
- `validation_known_source`: seeds 21 to 25, 43200 rows, built at commit `e451877`
- `trial`: seeds 81 to 99, 164160 rows, built at commit `8e09cf9`

## Thresholds

| Input | Common threshold | In the model file |
| --- | --- | --- |
| M1 score | 0.7434 | 0.7434 |
| M2, PLC-2 chlorine_mg_l | 0.0124 | 0.0124 |
| M2, PLC-3 pressure_bar | 0.0553 | 0.0553 |

M2 keeps the thresholds of its model file, which come from its own limit of 1 false alarm per day. M1 gets the lowest threshold with which all inputs together stay within 3 per day on `validation`. The next lower score of M1 gives 3.8. They are in [configs/trigger.yaml](../../../configs/trigger.yaml) and count only for these models.

## Next to the static rules

Per attack type: attacks detected, and in brackets the median time from the start of the attack to the end of the first flagged window. Online, every detection comes 5 s later, because a window closes 5 s after its end. An alarm is what the trigger calls an incident. The [baselines](../baselines/README.md) explain the columns. The static rules here are the two of the trigger: a command from an unknown address, and a setpoint in force outside the operator range.

On `validation`:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trigger | 5/5 (19 s) | 5/5 (26 s) | 5/5 (13 s) | 5/5 (73 s) | 1.00 | 0.57 | 3.0 | 1.02% |
| Static rules alone | 5/5 (19 s) | 4/5 (21 s) | 5/5 (13 s) | 0/5 | 0.70 | 1.00 | 0.0 | 0.00% |
| Static rules and M1 | 5/5 (19 s) | 4/5 (21 s) | 5/5 (13 s) | 1/5 (6 s) | 0.75 | 0.54 | 2.6 | 0.03% |
| Static rules and M2 | 5/5 (19 s) | 5/5 (26 s) | 5/5 (13 s) | 5/5 (73 s) | 1.00 | 0.91 | 0.4 | 0.99% |
| M1 alone | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 1/5 (6 s) | 0.55 | 0.46 | 2.6 | 0.03% |
| M2 alone | 0/5 | 3/5 (41 s) | 0/5 | 5/5 (73 s) | 0.40 | 0.69 | 0.8 | 0.99% |
| Candidate: trigger and a rule on the number of writes | 5/5 (19 s) | 5/5 (26 s) | 5/5 (13 s) | 5/5 (73 s) | 1.00 | 0.57 | 3.0 | 1.02% |

On `validation_known_source`:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trigger | 5/5 (19 s) | 5/5 (26 s) | 5/5 (13 s) | 5/5 (43 s) | 1.00 | 0.56 | 3.2 | 1.03% |
| Static rules alone | 0/5 | 4/5 (21 s) | 0/5 | 0/5 | 0.20 | 1.00 | 0.0 | 0.00% |
| Static rules and M1 | 5/5 (19 s) | 4/5 (21 s) | 5/5 (13 s) | 1/5 (6 s) | 0.75 | 0.52 | 2.8 | 0.04% |
| Static rules and M2 | 0/5 | 5/5 (26 s) | 0/5 | 5/5 (66 s) | 0.50 | 0.83 | 0.4 | 0.99% |
| M1 alone | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 1/5 (6 s) | 0.55 | 0.44 | 2.8 | 0.04% |
| M2 alone | 0/5 | 5/5 (41 s) | 0/5 | 5/5 (66 s) | 0.50 | 0.86 | 0.4 | 0.99% |
| Candidate: trigger and a rule on the number of writes | 5/5 (19 s) | 5/5 (26 s) | 5/5 (13 s) | 5/5 (43 s) | 1.00 | 0.56 | 3.2 | 1.03% |

On `trial`:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trigger | 19/19 (19 s) | 19/19 (22 s) | 19/19 (16 s) | 36/38 (51 s) | 0.98 | 0.57 | 3.6 | 0.68% |
| Static rules alone | 19/19 (19 s) | 19/19 (22 s) | 19/19 (16 s) | 0/38 | 0.60 | 1.00 | 0.0 | 0.00% |
| Static rules and M1 | 19/19 (19 s) | 19/19 (22 s) | 19/19 (16 s) | 0/38 | 0.60 | 0.48 | 3.2 | 0.04% |
| Static rules and M2 | 19/19 (19 s) | 19/19 (22 s) | 19/19 (16 s) | 36/38 (51 s) | 0.98 | 0.91 | 0.5 | 0.64% |
| M1 alone | 19/19 (19 s) | 0/19 | 19/19 (16 s) | 0/38 | 0.40 | 0.38 | 3.2 | 0.04% |
| M2 alone | 0/19 | 15/19 (24 s) | 0/19 | 36/38 (51 s) | 0.54 | 0.83 | 0.6 | 0.64% |
| Candidate: trigger and a rule on the number of writes | 19/19 (19 s) | 19/19 (22 s) | 19/19 (16 s) | 36/38 (51 s) | 0.98 | 0.57 | 3.6 | 0.68% |
