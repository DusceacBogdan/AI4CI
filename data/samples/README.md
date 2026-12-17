# Sample data

A 30-minute simulator run (seed 1), generated with:

```bash
python -m simulator --config configs/plant.yaml --seed 1 --duration 30m --out data/samples
```

| File | Content |
| --- | --- |
| `telemetry.jsonl` | Stream A: one `TelemetryEvent` per stage every 5 s |
| `modbus.jsonl` | Stream B: one `ModbusEvent` per transaction (HMI reads, operator and engineering writes) |

One JSON event per line, in arrival order, with the default imperfections on (arrival jitter up to 2 s, about 2% lost and 0.5% duplicated events). Each event's `ts` is its event time, so lines are not strictly sorted by `ts`. Telemetry is only shuffled within one 5 s batch, because the jitter (0 to 2 s) is shorter than the 5 s interval. About 0.1% of HMI reads get a "PLC busy" exception, so the file may contain a few `"status":"exception"` lines (this one has 1). The run covers the daily 08:10 to 08:25 maintenance window, so it contains two planned engineering writes (FC 16 from `10.0.1.30`). There are no attacks.

Running the same command again produces byte-identical files with the same numpy version (generated with numpy 2.5.5).
