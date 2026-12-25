# Week 4 demo: ingestion and windows

Recording and screenshots of the attacks (week 3) and the ingestion service (week 4) on the live stack, plus charts of the window features.

| File | Shows |
| --- | --- |
| `ingestion.gif`, `ingestion.mp4` | The whole terminal session below, recorded |
| `01-tests.png` | All 205 tests passing, in three parts side by side; the list leaves out the 31 cases of one test, the totals count them |
| `02-live-ingestion.png` | Three hours with four attacks (seed 44), stored while they are published; stored events match the simulator's files |
| `03-attacks-in-windows.png` | The injected attacks, and the feature rows of normal and attacked windows |
| `04-kill-and-restart.png` | Ingestion killed with `kill -9` and started again: no window differs from the run without a kill |
| `05-quarantine.png` | Four bad events and the reason stored for each |
| `06-late-events.png` | Delays of up to 20 s: late events are stored and marked (the count changes a little per run, because it depends on how fast Redis receives the events) |
| `07-block-source.png` | A command flood at 20x speed, stopped by blocking its source through the control API |
| `08-labels-protected.png` | The role of the online services cannot read the attack labels |
| `09-features-during-attacks.png` | Three features over the three hours, with the attacks shaded |
| `10-spoofing-mismatch.png` | Sensor spoofing: reported chlorine against the level the commands should give |

To regenerate, from the repository root (needs `vhs`, `jq` and matplotlib, and the Docker services running):

```bash
vhs docs/demo/week-4/ingestion.tape
.venv/bin/python docs/demo/week-4/plots.py
```

The recording uses Redis database 14 and runs named `demo-*`. `setup.zsh` holds its helper commands and removes that data at the end. If a recording stops halfway, remove the data with:

```bash
zsh -fc "source docs/demo/week-4/setup.zsh; cleanup"
```
