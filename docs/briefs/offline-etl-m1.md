# Brief: offline ETL, replay tool, baselines and M1

Design decisions for this work item, settled before and during the build. Plan sections: 2.6, 3.3 to 3.5, 4.1, 5.1 to 5.3, 6.1 and 6.3 of the [architecture document](../milestone-2-architecture.md). Commands are in the [README](../../README.md).

## Offline ETL

- **Two sources, one format.** `etl split` simulates the seeds of `configs/splits.yaml`. `etl run` reads a stored run from TimescaleDB as `etl_role`, read only. Both compute the features with `features/windows.py`.
- **Snapshot:** a folder with `windows.parquet` (one row per run, PLC and window), `attacks.jsonl` and `manifest.json` (config, seeds, git commit, feature version). It is replaced as a whole or not at all, and only if the folder really is an older version of the same snapshot.
- **Label rule:** a row gets the label of an attack when its PLC is the target and the window overlaps the attack, both ends included. Rows of other PLCs stay `normal`.
- **Attack-free rows:** `normal`, and not within 5 minutes after an attack on the same PLC, because chlorine needs that long to settle after a malicious setpoint.
- **Online against offline:** `etl run` counts the windows and values that differ from the live rows. Late events are the only allowed cause.
- **Test split:** defined before any model was trained, with a spoofing attack on PLC-3 that the training data does not have. It is not built during this work.
- **Not included:** the sweep runs. They belong to M2.

## Replay tool

Events go out in event-time order with their original timestamps, without copies, under a new run id. Arrival times are not stored, so lateness is not replayed. Labels are not copied.

## Detection metrics

They count attacks and alarms, never single windows.

- An attack is detected if at least one of its windows is flagged.
- Flagged windows of one PLC form one alarm while at most 10 unflagged windows (5 minutes) lie between them. An alarm is false if none of its windows belongs to an attack.
- The share of attack-free rows that are flagged is reported too. It exposes a detector that flags everything, because merging makes that a single alarm.

## Baselines

Static rules for detection, "next value equals current value" for M2, the majority class for M3. The rule policy and the runs with one stream removed need later components.

The static rules also run on `validation_known_source`, where scans and floods come from the address of the HMI. Without that case nobody could tell what M1 adds to a simple address check.

## M1

Isolation Forest on the attack-free rows of `train`, one model for all PLCs. Settled on trial seeds:

| Decision | Reason |
| --- | --- |
| Every tree sees all rows | With the default of 256 rows, many floods and scans are missed |
| No `unknown_source_commands` | It is always 0 in training, and a tree never splits on a constant |
| No `in_maintenance` | It is rare, so planned maintenance looked unusual |
| Limit of 3 false alarms per day | At 1 per day, the random state decides whether scans are found |

The limit was checked on 20 other days (seeds 41 to 60), with the thresholds fixed on `validation` and five random states: 20 of 20 floods and 20 of 20 scans from unknown addresses, 18 to 20 floods and 20 scans from the known address, at 3.0 to 3.4 false alarms per day. At 1 per day, the scans from unknown addresses were found by one of the five states.

Leaving out `write_gap_min_s` as well gives stable results at 1 per day, with 1.4 to 1.5 false alarms per day on the same 20 days, but only 10 to 12 of 20 floods from the known address. The plan lists write inter-arrival times as an input of M1, so the feature stays.

## Acceptance checks

1. Building a split twice gives identical `windows.parquet` and `attacks.jsonl`.
2. Labels and features of the published snapshots equal an independent calculation from the raw simulator files.
3. A live run without late events has 0 different values online and offline, also after a replay under a new id.
4. The published detection tables equal an independent implementation of the metrics.
5. M1 trained twice on the same snapshots gives identical scores, and the table over random states shows the spread.
6. Scoring one window takes less than 100 ms.
7. No command prints a password from a Redis or MLflow address, on success or on failure.
8. The build of a snapshot never deletes a file that does not belong to it.
9. All tests pass on Python 3.14 and 3.11, without skips.
