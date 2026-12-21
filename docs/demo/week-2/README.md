# Week 2 demo: Simulator v1

Recording and screenshots of the simulator tests and CLI, plus charts of the data it produces.

| File | Shows |
| --- | --- |
| `simulator.gif`, `simulator.mp4` | The whole terminal session below, recorded |
| `01-simulator-tests.png` | The 29 simulator tests passing |
| `02-full-suite.png` | The full suite (58 tests) passing |
| `03-one-day-run.png` | A one-day run (seed 7): event counts and sample telemetry and write events |
| `04-determinism.png` | Seed 7 twice gives identical files; seed 8 differs |
| `05-config-errors.png` | A missing config and a bad duration give one-line errors with exit code 2 |
| `06-redis-streams.png` | A 10-minute run published to Redis Streams; entry counts match the files |
| `07-plant-one-day.png` | Tank level, flows and chlorine over one day, with safe bands and engineering writes |
| `08-setpoint-response.png` | Chlorine reacting to a dosing setpoint write once flow resumes |
| `09-operator-writes-by-hour.png` | Operator writes per hour over 7 days: day shift vs night |

To regenerate, from the repository root (needs `vhs` and matplotlib; Redis must be running for step 5):

```bash
vhs docs/demo/week-2/simulator.tape
.venv/bin/python docs/demo/week-2/plots.py
```
