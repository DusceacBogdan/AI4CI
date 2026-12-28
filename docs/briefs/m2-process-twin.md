# Brief: M2, the process twin, and its sweep runs

Design decisions for this work item, settled in trials before the build. Plan sections: 4.1, 5.1 to 5.4, 6.1 and 6.3 of the [architecture document](../milestone-2-architecture.md).

All trial numbers below come from seeds 41 to 90: 40 days with one attack of each type, 20 days that also have spoofing at PLC-3, and 20 sweep days. Seeds 26 to 35 and 101 to 110 were not simulated.

## Sweep runs

- **Splits:** `sweep` (seeds 101 to 108) trains M2, `sweep_validation` (109 and 110) measures its rollouts. Both use `configs/scenarios/sweep.yaml`. A split has a new key `sweep: true`. The simulator config does not change, because a new key there would change every run id.
- **Steps:** every register gets a new value after 5 to 15 minutes. Half of the values come from the operator range, half from the full range of the register. A pump mode is the default in 85% of the steps.
- **Safe mode:** one PLC at a time, for 5 to 20 minutes, with 20 to 60 minutes between two phases. The code that switches it passes the times to `build_rows`.
- **All changes happen at the start of a window**, because a simulated action starts there too. With changes at random times, M2 predicted an outflow of 15 to 17 L/s in safe mode, where the plant gives 12.6. With changes at window starts it predicts 11.8 to 12.8.
- **No lost events.** A sweep is a controlled test, and it is the only training data in which the recorded setpoint is always the real one.

## Model

M2 predicts one window from the window before it. One gradient boosting model per target, for the whole plant: the means of the 8 sensors and the 3 pump states.

| Input | Source |
| --- | --- |
| The 8 sensor means and 3 pump states | the window before |
| The 8 setpoints in force, and safe mode on any PLC | the predicted window |
| The change of each of them | the predicted window minus the window before: the commands of the window |
| The dose gap, before and after the change | dose / flow setpoint, minus the current chlorine. 0 while the intake pump is off |

The dose gap is the distance between chlorine and the value that the dose and the flow lead to in the end. With no flow, the water in the dosing line stands still and chlorine does not move, so M2 leaves it unchanged while the pump is off.

While it runs, the chlorine model is a straight line on the two gaps, fitted by least squares, plus boosted trees for what is left over. It does not see the dose itself. For the plant's first-order lag, the change of a window mean is exactly linear in the two gaps.

| Decision | Trial result |
| --- | --- |
| Use the dose gap | The weakest of 40 spoofing attacks has a residual of 0.028 mg/L with it and 0.021 without, and 99.9% of the normal windows stay below 0.006 and 0.008 (trained on sweeps only) |
| Chlorine is unchanged while the intake is off, and its model does not see the dose | Without this, the rollout lets a high dose move chlorine in still water. From recorded starts with a stopped intake and dose 200, it was up to 0.62 and 0.90 mg/L off after 10 windows (two sets of sweep days). With only the gap set to 0, small errors of the trees still add up: at most 0.024 from normal starts (four sets), but 0.60 from a start at 3.5 mg/L |
| Fit a line on the gaps before the trees | Trees copy a line in steps. Largest error 2 windows after a dose change: 0.13 to 0.21 mg/L with trees alone, 0.005 to 0.010 with the line (four sets) |
| Train on `train` and the sweeps, not on `train` alone | The plant applies a write that the log misses. So the recorded setpoint keeps its old value and does not fit the sensor until the next write. Spoofing also looks like a lasting mismatch. With sweeps that covered the operator range thinly and no dose gap, M2 learned to expect it and found 0 to 1 of 40 spoofing attacks |
| Flow, level, pressure and pump models do not see chlorine, pH or the dosing setpoints | The dose does not move water. One model predicted 29 L/s of inflow after a dose of 200 g/h, the plant gives 35 |
| Pressures are predicted as a value, all other sensors as a change | Error of the intake pressure 2 windows ahead: 0.036 against 0.059 bar |

**Rollout:** the prediction becomes the state of the next step. The setpoints and safe mode of every step are given by the caller.

**Randomness:** this training has none. The spread is measured by drawing the training days again with replacement.

## Detection

- **Score of a sensor:** the absolute value of its residual, averaged with its sign over the last 4 windows.
- **Sensors that raise an alarm:** chlorine at PLC-2 and pressure at PLC-3. Each follows a setpoint directly. The inflow and the intake pressure jump when the pump switches, at a moment that no input tells. With all 8 sensors and a limit of 1 false alarm per day, the thresholds for chlorine and pressure rise so far that most spoofing is missed. **This choice uses knowledge of the simulated attacks:** a falsified tank level or flow would not raise an alarm by M2.
- **Threshold:** the lowest value with at most *k* false alarms on `validation` and at most 5% of the attack-free rows of the PLC flagged. *k* is the same for both sensors, and the largest for which both together stay within the limit. The search of M1 stops too early here: a lost write gives a long, even residual, and a threshold close to it cuts one alarm into many.
- **Limit: 1 false alarm per day.** On the trial days this finds the same spoofing attacks as a limit of 3.

At this limit the trials found 79 of 80 spoofing attacks at 0.8 to 1.0 false alarms per day. With training days drawn again: 79 of 80 each time, at 0.8 to 1.7 per day. Lost writes cost 0.25 false alarms per day and the one missed attack.

M2 is not the detector for malicious setpoints, because it is told the setpoint. The rule "setpoint in force outside the operator range" is added to the static rules for a fair comparison.

## Code

| File | Content |
| --- | --- |
| `etl/sweep.py`, `etl/splits.py`, `configs/` | Sweep plan and run, the new splits |
| `models/m2.py` | Everything that serving needs: inputs, prediction, rollout, scores |
| `models/__init__.py` | Loading of a model file, for M1 and M2 |
| `evaluation/m2.py` | Errors next to persistence, rollout errors, comparison with the plant physics |
| `training/m2.py` | Fit, thresholds, results, MLflow |
| `training/command.py` | The MLflow start and error handling of `training/m1.py`, now shared |

A new split `trial` (seeds 81 to 99, scenario of the test runs) measures the finished model on days that no trial used with attacks. Nothing is chosen on it.

## Acceptance checks

1. Building a sweep split twice gives identical files. `data/samples/` and the `windows.parquet` of `train`, `validation` and `validation_known_source` stay byte-identical.
2. In every row of the sweep snapshots, the setpoints and safe mode equal the real state of the simulated plant.
3. The published errors, false alarms and detections equal an independent calculation.
4. After 2 and after 10 windows the rollout is within 0.05 mg/L of the plant physics for every dose from 0 to 200 g/h, also in safe mode and with a stopped intake. After 10 windows it is within 1.5 L/s for the outflow in safe mode. The check after 2 windows is needed: a model trained with the settings of the two windows swapped is 0.015 mg/L off after 10 windows, but 0.098 after 2.
5. On `validation`, chlorine has a lower error than persistence at 1, 2 and 10 windows. On seeds 109 and 110 its rollout error at 10 windows is at most half that of persistence.
6. The results report every sensor, also where persistence or a rule is better, and the spread over resampled training days and over the `trial` days.
7. Training twice on the same snapshots gives identical predictions. Training uses attack-free rows of `train` and `sweep` only.
8. Scoring one window takes less than 100 ms.
9. No command prints a password from an MLflow address. A failed run leaves the old results in place.
10. All tests pass on Python 3.14 and 3.11, without skips.
