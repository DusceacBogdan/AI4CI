# Demo: live detection

Recording and screenshots of the whole live path: simulator, Redis, ingestion, model server and trigger. Nothing is replayed from files.

| File | Shows |
| --- | --- |
| `live-detection.gif`, `live-detection.mp4` | The whole terminal session below, recorded in 3.4 minutes |
| `01-tests.png` | The 75 tests of the trigger, with Redis and TimescaleDB. The whole project has 483 |
| `02-live-day.png` | One simulated day with four attacks (seed 41, the day of the main README) at 1000 times real speed. The trigger prints each incident when it opens and closes |
| `03-incidents-and-attacks.png` | The seven incidents next to the true attacks, and what M3 says about each |
| `04-without-models.png` | The model server is stopped. The rule on the number of writes still finds two floods from the address of the operator station |
| `05-scores-of-the-day.png` | The scores of M1 and M2 over the same day, with their thresholds |

What to know when you read them:

- **All four attacks open an incident, and three more incidents are false alarms by M1.** One day does not give a rate: on the 19 `trial` days it is 3.6 false alarms per day, above the limit of 3 in the plan. See the [results](../../results/trigger/README.md).
- **M3 calls the three false alarms normal here.** That is not always so: on the `trial` days, it called 3 of 69 false alarms an attack. The trigger does not ask M3. `classify.py` does it for the demo, and the decision layer will do it later.
- **An incident can open a few seconds before its attack.** The time of an incident is the start of the 30 s window in which the attack begins.
- **The trigger never sees the attacks.** Only the comparison reads them, with the admin role.

To regenerate, from the repository root (needs `vhs` and matplotlib, the Docker services running, and the champions registered as in "Live alerts" of the main README):

```bash
vhs docs/demo/live-detection/live-detection.tape
.venv/bin/python docs/demo/live-detection/plots.py
```

No other trigger or model server may run at the same time. The recording uses Redis database 14 and runs named `demo-*`. `setup.zsh` holds its helper commands and removes that data at the end. If a recording stops halfway, remove the data with:

```bash
zsh -fc "source docs/demo/live-detection/setup.zsh; cleanup"
```
