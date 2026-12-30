# Brief: online trigger

A service that checks every closed window with the static rules, M1 and M2, writes alerts and groups them into incidents. Plan sections: 3.2 to 3.4, 4.1, 5.4, 6.1 and 6.3 of the [architecture document](../milestone-2-architecture.md).

An **alert** is one window of one PLC in which at least one input fired. An **incident** is a group of alerts of one PLC that lie close together.

## Checked before the design

Trials on seeds 41 to 80 with the champions, thresholds always from other days than the measured ones.

- **The common limit.** On `validation`, the static rules and both models with the thresholds of their model files give 15 false alarms in 5 days: exactly 3.0 per day. Alone, M1 gives 13 and M2 4. Two of those of M2 belong to an alarm that a rule raises for an attack.
- **How to share the limit.** M2 can get more of it and M1 less. On 16 random draws of 5 validation days out of 40, that lowers the recall on days with scans and floods from the HMI address from 0.97 to 0.64 (median): M1 then loses the scans. With the M2 limit of the published model, recall is 0.99 on days like `trial` and 0.97 on days with a known address. False alarms on the other 35 days: 1.8 to 5.0 per day, median 2.5. Five validation days fix the rate only roughly.
- **Repeated floods.** M1 flags a flood from a known address mainly in the window in which a pair of source and register is new. A second flood from the HMI at PLC-2 or PLC-3 was found in 0 to 9 of 20 runs. The rule "more writes than in any attack-free window of `train`" (more than 2) finds 20 of 20, with no false alarm on `validation`, `trial` and 40 more days. So it is the third static rule. The user approved it on 30 December 2026, see the [plan changes](../plan-changes.md).

## Design

`python -m ingestion.trigger [--drain]`. One process per database, held by an advisory lock, like ingestion. It connects as `app_role`.

**Input.** It reads closed windows from `window_features`, in time order per run, and asks the database twice a second. So ingestion needs no change, and a window that was closed while the trigger was down is checked later. For each window it reads the rules from the three rows and sends the last 5 windows to `POST /score`. A run with fewer windows is sent with `from_run_start`. This is known for sure, because ingestion stores every window of a run.

**Inputs of an alert**

| Name | Fires at a PLC when |
| --- | --- |
| `unknown_source` | a command came from an address outside the asset inventory |
| `setpoint_range` | a setpoint in force is outside the operator range |
| `write_count` | more than 2 writes came in the window, function codes 6 and 16 together. Also in planned maintenance |
| `m1` | the M1 score is at the common threshold or above |
| `m2` | the residual of the alarm sensor of this PLC is at its threshold or above: chlorine at PLC-2, pressure at PLC-3. PLC-1 has none |

The first three are the static rules. They need no model. The 2 of `write_count` is the most in any attack-free window of `train`. `evaluation.trigger choose` stops if that is no longer true.

**Common thresholds.** `configs/trigger.yaml` holds them. `python -m evaluation.trigger choose` writes it: M2 keeps the thresholds of its model file, which come from its own limit of 1 per day. M1 gets the lowest threshold with which all inputs together stay within 3 false alarms per day on `validation`, searching down from the highest score as in the training of M1.

**Tied to the models.** The file also holds the versions and the model file thresholds that the server gives for these models. The version alone is not enough, because every MLflow counts its own versions. If an answer has other ones, the thresholds do not fit its scores. The trigger then treats the models as silent. The order for a new model: promote it, choose the thresholds, stop the trigger, `/reload`, start the trigger. The windows wait in the database, so nothing is lost.

**Silent models.** If the server is down, sends nothing for 1 s, refuses the rows, or serves other models, the rules go on alone. This is one case with one treatment, and it is visible in three places:

- The trigger prints one line when the models fall silent or the reason changes, and one when they answer again, with the number of windows.
- Every checked window has a row in the new table `trigger_windows`. `problem` holds the reason. `unknown` lists the inputs without an answer, such as `PLC-2 m2`. It is also filled where a residual is `null`: in the first 4 windows of a run and after lost readings.
- An incident does not end because of silence, see below.

Windows without models are not scored again later. An attack that only M1 can see in that time stays undetected.

**Incidents.** One per run and PLC, because the actions of the plan act on one PLC, and the false alarms are counted per PLC. An attack on two PLCs gives two incidents.

- It starts with the first alert of a PLC that has no open incident.
- It continues with every alert until it ends.
- It ends after 11 windows (5.5 minutes) without an alert. This is the same grouping as an alarm in [metrics.py](../../evaluation/metrics.py), so incidents and measured alarms are the same thing while the inputs have answers. A window counts only if every input that fired in this incident had an answer. So a silent M2 cannot end a spoofing incident, and such an incident can hold two measured alarms.
- `opened_at` is the start of the first window with an alert, `closed_at` the end of the last one. `inputs` collects all inputs that fired so far.

**Restart.** The alerts, the changed incidents and the row in `trigger_windows` of one window are one transaction. The last row of a run in `trigger_windows` is where the next start goes on. So a stop at any moment neither loses nor repeats an alert. A unique index on run, PLC and window guards this as well.

**Schema.** `db/init/003_trigger.sql` adds the missing columns, `trigger_windows` and the rights. It runs by itself on a new volume and can be repeated on an existing one. Existing data stays.

**M3 is left out.** The plan gives it to the decision layer (`classify_incident`), which has to ask again during an incident anyway.

## Limits

- `write_count` does not see an attack with 2 writes or fewer per window. The number fits this simulated plant only: a plant with more normal writes needs its own.
- Several setpoint changes at one PLC within 30 s fire `write_count` as well. On the 10 sweep days, where setpoints change far more often than normal, 19 of 86,400 windows have 3 or 4 writes.
- The M3 training and its results use the rules from before `write_count`. They stay valid as they are.
- If both streams fall silent, no window closes, and no alert can come. The trigger cannot tell this from the end of a run. An incident that is open at that moment stays open.
- Ingestion does not know about safe mode yet. After safe mode starts, the recorded setpoints are wrong until the next write. So `setpoint_range` can go on after an attack, and `m2` can fire. The decision layer has to record its actions first.
- A lost setpoint write looks like spoofing. It gives one false incident of up to 3.3 hours, and an attack in that time joins it.
- Many false incidents fall in the first hour of a run: 8 of 15 on `validation`, 23 of 69 on `trial`. Every pair of source and register is new then, and M1 reacts to new pairs.
- An incident of one single `m1` alert and nothing else was false every time: 13 on `validation`, 14 on `validation_known_source`, 60 on `trial`. Before `write_count`, three of them were floods at PLC-1. An attack with 2 writes or fewer per window can still look like this, so the decision layer can wait before it acts on one, but must not drop it.
- Check 9 is met in all but one window. In the published live runs, 1 of 2160 windows took 115.2 ms with the commit, during a short stall of the machine with six simulators at 180x. The median is 20.4 ms. Five runs before that, 1800 windows, stayed below 37 ms. A window lasts 30 s, so such a stall costs no alert.
- The time limit of 1 s counts for each read. A server that sends an answer in single bytes can hold a window longer.
- A server that accepts requests but does not answer costs 1 s per window. In runs faster than 30x, the trigger then falls behind and catches up later.

## Code

| File | Content |
| --- | --- |
| `ingestion/trigger.py` | Rules, request, decision, storage, command line. No new top level package, so Section 9 of the plan stays as it is |
| `db/init/003_trigger.sql` | Schema |
| `configs/trigger.yaml` | Common thresholds and the models they belong to |
| `evaluation/trigger.py` | `choose`: thresholds and `docs/results/trigger/`. `runs RUN_ID ...`: compares stored runs with the offline calculation, writes `docs/results/trigger/live/` |
| `configs/scenarios/only_*.yaml` | One attack type each, for the live runs (Section 6.2 needs them as well) |
| `configs/scenarios/repeated_flood.yaml` | Two floods at PLC-2 from the address of the HMI |
| `tests/test_trigger.py` | Tests |

## Acceptance checks

1. **Online equals offline.** For stored runs, the alerts (window, PLC, inputs, both scores within 1e-9) and the incidents (start, end, number of alerts) equal those computed from the raw events with `static_rules`, `m1.score`, `m2.score` and `group_alarms`. Holds for one run of each attack type and one attack-free run through the live path, with the intake pump on and off, with lost events and in the first windows of a run. Catches `>` in place of `>=`, the thresholds of the model file in place of the common ones, a residual at the wrong PLC, and 4 windows in place of 5.
2. **Safe mode.** The same equality on rows of a run with safe mode switched on and off, stored with the flags set. The rows in the request equal the stored ones, flags included: a model that ignores a flag would hide a loss. Catches a request that drops the flags or takes them as 0.
3. **The limit.** With `configs/trigger.yaml`, all inputs together give at most 3 false alarms per day on `validation`. A search from the outside finds that the next lower M1 score exceeds the limit. `trial` is reported and nothing is chosen on it. Catches thresholds chosen for each model alone.
4. **Restart.** Stops before the commit, after it, and with `kill -9` at random moments, during an incident and between two, leave the same alerts and incidents as a run without a stop. Two trigger processes at once: the second one ends with one line. Catches a progress mark outside the transaction.
5. **Silent models.** With the server stopped, hanging, answering 422, 500 or nonsense, or serving another version or other thresholds: rule alerts are the same as with models, no alert has a score, every window has a `problem`, and the output says so once per reason. After the server is back, the next window has scores again. Holds during an open incident: one that `m2` raised stays open, one that a rule raised ends after 11 windows. Catches a missing answer that counts as "no alarm".
6. **Unknown residuals.** A `null` residual gives no alert, an entry in `unknown`, and no quiet window for an incident with `m2`. Holds at the start of a run and after lost readings, with the pump on and off. Catches `null` read as 0.
7. **Incidents.** Alerts with 10 windows between them share an incident, with 11 they do not. Two PLCs and two runs never share one. An alert after the end opens a new one. Catches an error by one window, and a state that is not kept per run.
8. **No labels, no secrets.** The trigger works as `app_role`, reads no label, and importing it loads no code of `etl`, `evaluation`, `training` or `simulator`. A fake password in `--models` or in the database settings appears in no output and in no row, on success and on failure. Catches an exception text that quotes the address.
9. **Time.** From the question for new windows to the end of the transaction, the longest time is under 100 ms over at least 500 windows of the live runs. `latency_ms` ends just before the commit, the summary line of the trigger includes it. With 100 stored days in the database, the queries take a few ms. Catches a query that reads the whole table for every window.
10. **Comparison.** The results show recall, precision, time to detect and false alarms per day for the static rules alone, with M1, with M2 and with both, per attack type, on both validation splits and `trial`.
11. **From a fresh checkout.** The commands in `README.md`, in order, end with visible alerts. The SQL file works on a new volume and on an existing one, twice in a row. An old database gives one line that names the command.
12. **The rule on writes.** Exactly 2 writes in a window do not fire and 3 do, for function code 6, for 16 and for a mix, in planned maintenance as well. No attack-free window of the test runs fires, with the pump on or off and with lost events. Safe mode changes nothing: it writes no command, and a command to a PLC in safe mode still counts. Offline gives the same flags. A second flood from the same known address at PLC-2 or PLC-3 opens an incident with a silent model server. Catches "2 or more", and a count of one function code only.
