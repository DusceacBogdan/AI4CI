# M2: process twin

With thresholds for at most 1 false alarm per simulated day, M2 detects 5 of 5 spoofing attacks on `validation`, at 0.8 false alarms per day. The best static rule detects 0 of them and M1 1. On the 19 days of `trial`, on which nothing was chosen, M2 detects 36 of 38 at 0.6 false alarms per day.

On `validation`, the prediction error of M2 is lower than that of persistence for 7 of 8 sensors at 1 window ahead, and for 8 of 8 at 10 windows ahead. In the comparison with the plant physics, chlorine is at most 0.006 mg/L off after 2 windows and 0.004 mg/L after 10.

- **The choice of the alarm sensors uses knowledge of the simulated attacks.** Only chlorine at PLC-2 and pressure at PLC-3 raise an alarm, because each follows a setpoint directly. The residual of a falsified tank level or flow raises no alarm.
- **M2 does not replace the rule for malicious setpoints.** It is told the setpoint in force, so a dangerous dose with the expected effect is no mismatch. On `validation`, the rule "setpoint in force outside the operator range" detects 4 of 5 (median time to detect 21 s), M2 3 of 5 (median time to detect 41 s). On `trial`, the rule detects 19 of 19 (median time to detect 22 s), M2 15 of 19 (median time to detect 24 s). What M2 can see is a mismatch around the attack: a write that was lost from the log, or the step at its start or end, which happens inside a window while M2 expects the effect of a whole one. A small step can stay hidden, and so can one at the start of a window.
- **A false alarm can count once and still last long.** The longest one: 198.5 minutes on `validation`, 170 minutes on `trial`. Share of the attack-free windows that are flagged: 0.0% at PLC-2 and 2.9% at PLC-3 on `validation`, 1.0% at PLC-2 and 1.0% at PLC-3 on `trial`. An attack during a running false alarm at the same PLC counts as detected, and the alarm then no longer counts as false.
- **The numbers on `validation` can be optimistic.** The thresholds were chosen on the same runs. The ones on `trial` are not affected by that. The training does not use the test runs.
- **The false alarms on the two validation splits are one measurement, not two.** Both have the same normal traffic.

Written by `python -m training.m2`. All numbers are in [summary.json](summary.json). MLflow run: `f2d0752451b54a2b872c1360f67e28d9`, experiment `m2`.

- `train`: seeds 1 to 20, 172800 rows, built at commit `e451877`
- `sweep`: seeds 101 to 108, 69120 rows, built at commit `8e09cf9`
- `validation`: seeds 21 to 25, 43200 rows, built at commit `e451877`
- `validation_known_source`: seeds 21 to 25, 43200 rows, built at commit `e451877`
- `trial`: seeds 81 to 99, 164160 rows, built at commit `8e09cf9`
- `sweep_validation`: seeds 109 to 110, 17280 rows, built at commit `8e09cf9`

## Next to the static rules and M1

Per attack type: attacks detected, and in brackets the median time from the start of the attack to the end of the first flagged window. Online, every detection comes 5 s later, because a window closes 5 s after its end. The [baselines](../baselines/README.md) explain the columns and the rules. M1 has its own limit of 3 false alarms per day.

On `validation`:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 | 0/5 | 3/5 (41 s) | 0/5 | 5/5 (73 s) | 0.40 | 0.69 | 0.8 | 0.99% |
| M1 | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 1/5 (6 s) | 0.55 | 0.46 | 2.6 | 0.03% |
| Plan: outside the safe band or write from an unknown address | 5/5 (19 s) | 2/5 (97 s) | 1/5 (94 s) | 0/5 | 0.40 | 1.00 | 0.0 | 0.00% |
| Outside the safe band only | 0/5 | 2/5 (97 s) | 0/5 | 0/5 | 0.10 | 1.00 | 0.0 | 0.00% |
| Write from an unknown address only | 5/5 (19 s) | 0/5 | 1/5 (94 s) | 0/5 | 0.30 | 1.00 | 0.0 | 0.00% |
| Any command from an unknown address | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 0/5 | 0.50 | 1.00 | 0.0 | 0.00% |
| Setpoint in force outside the operator range | 0/5 | 4/5 (21 s) | 0/5 | 0/5 | 0.20 | 1.00 | 0.0 | 0.00% |

On `validation_known_source`, where reconnaissance and flood come from the address of the HMI:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 | 0/5 | 5/5 (41 s) | 0/5 | 5/5 (66 s) | 0.50 | 0.86 | 0.4 | 0.99% |
| M1 | 5/5 (19 s) | 0/5 | 5/5 (13 s) | 1/5 (6 s) | 0.55 | 0.44 | 2.8 | 0.04% |
| Plan: outside the safe band or write from an unknown address | 0/5 | 4/5 (79 s) | 0/5 | 0/5 | 0.20 | 1.00 | 0.0 | 0.00% |
| Outside the safe band only | 0/5 | 4/5 (79 s) | 0/5 | 0/5 | 0.20 | 1.00 | 0.0 | 0.00% |
| Write from an unknown address only | 0/5 | 0/5 | 0/5 | 0/5 | 0.00 | none | 0.0 | 0.00% |
| Any command from an unknown address | 0/5 | 0/5 | 0/5 | 0/5 | 0.00 | none | 0.0 | 0.00% |
| Setpoint in force outside the operator range | 0/5 | 4/5 (21 s) | 0/5 | 0/5 | 0.20 | 1.00 | 0.0 | 0.00% |

## Other false alarm limits

The threshold of a sensor is the lowest one with at most *k* false alarms on `validation` and at most 5% of the attack-free rows of its PLC flagged. *k* is the same for both sensors, and the largest for which both together stay within the limit. The published model has the limit of 1 per day. It was settled in the trials before the build (seeds 41 to 80), where a limit of 3 found the same spoofing attacks. Here, on `validation`, the limit of 1 finds 5 of 5 and a limit of 3 finds 5.

| False alarm limit | Chlorine, PLC-2 (mg/L) | Pressure, PLC-3 (bar) |
| --- | --- | --- |
| 0.5 per day | 0.0143 | 0.1484 |
| 1 per day | 0.0124 | 0.0553 |
| 2 per day | 0.0072 | 0.0276 |
| 3 per day | 0.0067 | 0.0218 |

On `validation`:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2, at most 0.5 per day | 0/5 | 2/5 (22 s) | 0/5 | 5/5 (73 s) | 0.35 | 0.80 | 0.4 | 0.92% |
| M2, at most 1 per day | 0/5 | 3/5 (41 s) | 0/5 | 5/5 (73 s) | 0.40 | 0.69 | 0.8 | 0.99% |
| M2, at most 2 per day | 0/5 | 5/5 (46 s) | 0/5 | 5/5 (43 s) | 0.50 | 0.55 | 2.0 | 1.04% |
| M2, at most 3 per day | 0/5 | 5/5 (46 s) | 0/5 | 5/5 (43 s) | 0.50 | 0.46 | 2.8 | 1.06% |

On `validation_known_source`, with the same thresholds:

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2, at most 0.5 per day | 0/5 | 5/5 (41 s) | 0/5 | 5/5 (66 s) | 0.50 | 0.92 | 0.2 | 0.92% |
| M2, at most 1 per day | 0/5 | 5/5 (41 s) | 0/5 | 5/5 (66 s) | 0.50 | 0.86 | 0.4 | 0.99% |
| M2, at most 2 per day | 0/5 | 5/5 (16 s) | 0/5 | 5/5 (43 s) | 0.50 | 0.57 | 2.0 | 1.04% |
| M2, at most 3 per day | 0/5 | 5/5 (16 s) | 0/5 | 5/5 (43 s) | 0.50 | 0.48 | 2.8 | 1.06% |

## The `trial` days

Nothing was chosen on them. `trial` has the scenario of the test runs: the four attacks and spoofing at PLC-3 as well. The threshold of M1 comes from `validation` too.

| Detector | Command flood | Malicious setpoint | Reconnaissance | Sensor spoofing | Event recall | Alarm precision | False alarms per day | Attack-free rows flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 | 0/19 | 15/19 (24 s) | 0/19 | 36/38 (51 s) | 0.54 | 0.83 | 0.6 | 0.64% |
| M1 | 19/19 (19 s) | 0/19 | 19/19 (16 s) | 0/38 | 0.40 | 0.38 | 3.2 | 0.04% |
| Plan: outside the safe band or write from an unknown address | 19/19 (19 s) | 11/19 (87 s) | 2/19 (33 s) | 0/38 | 0.34 | 1.00 | 0.0 | 0.00% |
| Outside the safe band only | 0/19 | 11/19 (87 s) | 0/19 | 0/38 | 0.12 | 1.00 | 0.0 | 0.00% |
| Write from an unknown address only | 19/19 (19 s) | 0/19 | 2/19 (33 s) | 0/38 | 0.22 | 1.00 | 0.0 | 0.00% |
| Any command from an unknown address | 19/19 (19 s) | 0/19 | 19/19 (16 s) | 0/38 | 0.40 | 1.00 | 0.0 | 0.00% |
| Setpoint in force outside the operator range | 0/19 | 19/19 (22 s) | 0/19 | 0/38 | 0.20 | 1.00 | 0.0 | 0.00% |

On single days: 0 to 3 false alarms, and 1 to 2 of 2 spoofing attacks detected.

## Spread over the training days

The training has no randomness. So the days of `train` and `sweep` are drawn again with replacement, and each draw gets its own models and thresholds.

| Training days | Threshold chlorine | Threshold pressure | Spoofing on `validation` | False alarms per day | Spoofing on `trial` | False alarms per day |
| --- | --- | --- | --- | --- | --- | --- |
| as they are (the published model) | 0.0124 | 0.0553 | 5/5 | 0.8 | 36/38 | 0.6 |
| random state 0 | 0.0076 | 0.0528 | 5/5 | 0.8 | 36/38 | 1.3 |
| random state 1 | 0.0077 | 0.0510 | 5/5 | 0.8 | 36/38 | 1.3 |
| random state 2 | 0.0121 | 0.0528 | 5/5 | 0.8 | 36/38 | 0.5 |
| random state 3 | 0.0135 | 0.0536 | 5/5 | 0.8 | 36/38 | 0.7 |
| random state 4 | 0.0095 | 0.0553 | 5/5 | 0.8 | 36/38 | 1.1 |

## Prediction errors

Mean absolute error of M2, in brackets the one of persistence ("the sensor keeps its value"). One window is 30 s. M2 gets the setpoints and safe mode that were recorded in the windows ahead, persistence does not use them. The outflow follows the water demand, which neither of them knows.

On the attack-free rows of `validation`, over the same pairs of windows as in the baselines:

| PLC | Sensor | 1 ahead | 2 ahead | 10 ahead |
| --- | --- | --- | --- | --- |
| PLC-1 | `inflow_lps` | 0.2690 (0.2907) | 0.4026 (0.5087) | 1.0565 (2.2661) |
| PLC-1 | `pressure_bar` | 0.0173 (0.0222) | 0.0259 (0.0354) | 0.0840 (0.1404) |
| PLC-2 | `chlorine_mg_l` | 0.0040 (0.0048) | 0.0040 (0.0050) | 0.0045 (0.0072) |
| PLC-2 | `inflow_lps` | 0.2700 (0.2945) | 0.4225 (0.5150) | 1.2003 (2.2649) |
| PLC-2 | `ph` | 0.0067 (0.0093) | 0.0067 (0.0093) | 0.0067 (0.0096) |
| PLC-3 | `outflow_lps` | 0.2459 (0.2462) | 0.3427 (0.3438) | 0.6960 (0.7029) |
| PLC-3 | `pressure_bar` | 0.0119 (0.0098) | 0.0119 (0.0102) | 0.0121 (0.0137) |
| PLC-3 | `tank_level_m` | 0.0047 (0.0098) | 0.0048 (0.0187) | 0.0085 (0.0907) |

M2 is not better than persistence for `pressure_bar` at PLC-3 (1, 2 ahead).

On `sweep_validation`, where every setpoint is stepped over its full range:

| PLC | Sensor | 1 ahead | 2 ahead | 5 ahead | 10 ahead | 20 ahead |
| --- | --- | --- | --- | --- | --- | --- |
| PLC-1 | `inflow_lps` | 0.7083 (0.9650) | 1.0237 (1.8210) | 1.6390 (4.2981) | 2.3215 (8.1216) | 3.1420 (13.5551) |
| PLC-1 | `pressure_bar` | 0.0461 (0.0631) | 0.0570 (0.1143) | 0.0780 (0.2627) | 0.1100 (0.4917) | 0.1526 (0.8169) |
| PLC-2 | `chlorine_mg_l` | 0.0054 (0.0213) | 0.0066 (0.0390) | 0.0103 (0.0896) | 0.0150 (0.1641) | 0.0244 (0.2653) |
| PLC-2 | `inflow_lps` | 0.7014 (0.9655) | 1.0403 (1.8207) | 1.6675 (4.2982) | 2.3293 (8.1207) | 3.0287 (13.5548) |
| PLC-2 | `ph` | 0.0077 (0.0124) | 0.0081 (0.0162) | 0.0093 (0.0282) | 0.0109 (0.0459) | 0.0133 (0.0702) |
| PLC-3 | `outflow_lps` | 0.2421 (0.4054) | 0.3400 (0.6739) | 0.5343 (1.3577) | 0.7556 (2.3872) | 1.0711 (3.9621) |
| PLC-3 | `pressure_bar` | 0.0117 (0.0495) | 0.0116 (0.0899) | 0.0116 (0.2088) | 0.0116 (0.3969) | 0.0118 (0.6502) |
| PLC-3 | `tank_level_m` | 0.0047 (0.0104) | 0.0050 (0.0196) | 0.0066 (0.0471) | 0.0110 (0.0897) | 0.0238 (0.1623) |

M2 has the lower error for every sensor and horizon.

## Next to the plant physics

The equations of the simulator without noise, with a constant demand and a tank level of 3.2 m at the start. M2 first, in brackets the plant.

Chlorine (mg/L) after a change of the dose from 55 g/h, with the intake pump running and stopped. In still water, the dose does not move chlorine:

| Dose (g/h) | Running, after 2 windows | Running, after 10 windows | Stopped, after 2 windows | Stopped, after 10 windows |
| --- | --- | --- | --- | --- |
| 0 | 0.222 (0.217) | 0.001 (0.004) | 0.437 (0.437) | 0.437 (0.437) |
| 25 | 0.320 (0.317) | 0.199 (0.201) | 0.437 (0.437) | 0.437 (0.437) |
| 55 | 0.437 (0.437) | 0.437 (0.437) | 0.437 (0.437) | 0.437 (0.437) |
| 75 | 0.513 (0.516) | 0.595 (0.594) | 0.437 (0.437) | 0.437 (0.437) |
| 100 | 0.614 (0.616) | 0.793 (0.790) | 0.437 (0.437) | 0.437 (0.437) |
| 126 | 0.721 (0.720) | 0.999 (0.995) | 0.437 (0.437) | 0.437 (0.437) |
| 150 | 0.817 (0.815) | 1.188 (1.184) | 0.437 (0.437) | 0.437 (0.437) |
| 175 | 0.914 (0.915) | 1.383 (1.380) | 0.437 (0.437) | 0.437 (0.437) |
| 196 | 0.995 (0.999) | 1.547 (1.545) | 0.437 (0.437) | 0.437 (0.437) |
| 200 | 1.010 (1.015) | 1.581 (1.577) | 0.437 (0.437) | 0.437 (0.437) |

After safe mode starts on one PLC, with a dose of 200 g/h before and the intake running:

| PLC in safe mode | Chlorine (mg/L) after 2 windows | Chlorine (mg/L) after 10 windows | Outflow (L/s) after 2 windows | Outflow (L/s) after 10 windows |
| --- | --- | --- | --- | --- |
| PLC-1 | 1.587 (1.587) | 1.587 (1.587) | 12.5 (12.6) | 12.5 (12.6) |
| PLC-2 | 1.015 (1.009) | 0.446 (0.447) | 12.5 (12.6) | 12.5 (12.6) |
| PLC-3 | 1.587 (1.587) | 1.587 (1.587) | 12.5 (12.6) | 12.5 (12.6) |

The largest differences are 0.006 mg/L of chlorine and 0.08 L/s of outflow after 2 windows, and 0.004 mg/L and 0.10 L/s after 10.

## Score over one validation day

![M2 scores over one day](score-one-day.png)

## Model

- One gradient boosting model for each of the 8 sensors and 3 pumps, 200 trees each, trained on 78125 pairs of attack-free windows of `train` and `sweep`.
- Inputs: the state of the window before, the setpoints in force and safe mode in the predicted window and their change, and the dose gap before and after the change. The dose gap is the distance between chlorine and the value that the dose and the flow lead to in the end.
- Chlorine stays unchanged while the intake pump is off, because it does not move in still water. While the pump runs, it is a straight line on the two gaps, fitted by least squares, plus the trees for what is left over. The trees alone would copy the line in steps. They do not see the dose itself, only the gaps.
- The models of flow, level, pressure and pumps do not see chlorine, pH or the dosing setpoints, because the dose does not move water. The dosing pump sees its own mode.
- The sweeps are needed for two reasons. They show doses that operators never use. And no write is lost in them. The plant applies a write that the log misses, so the recorded setpoint keeps its old value and does not fit the sensor until the next write. Spoofing also looks like a lasting mismatch, so M2 must not learn to expect one.
- Score of a sensor: its residual averaged with its sign over the last 4 windows, without the sign.
- The design was chosen in trials on seeds 41 to 90. The seeds of `trial` were used there only as sweep days, never with attacks.
- Scoring one window takes 9.7 ms (median of 200 windows, longest 13.2 ms). The plan allows 100 ms per window for the whole trigger.
- The model file holds the models, the line of chlorine, the names of their inputs and targets, the feature version, the thresholds, the number of training pairs and the scikit-learn version.
