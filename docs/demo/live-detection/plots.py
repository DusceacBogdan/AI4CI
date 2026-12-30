"""Chart of the scores during the demo day, with the attacks and the incidents.

Run from the repository root, with MLflow running and the champions registered:
    .venv/bin/python docs/demo/live-detection/plots.py
Needs matplotlib (not a project dependency). It simulates the day of the recording again, builds the rows with
features/windows.py and calls the models directly. The recording does the same through Redis, the database and the
model server. The attack labels only shade the chart.
"""

import os
import sys
from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa

OUT = Path(__file__).parent
sys.path.insert(0, str(OUT.parents[2]))
from common.reference import load_reference
from evaluation.metrics import group_alarms
from features.windows import build_rows
from ingestion.trigger import CONFIG, load_settings, rules
from models import SCHEMA, m1, m2
from models.registry import champions
from simulator.config import load_config
from simulator.run import simulate

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#e9e9e9"
plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED, "axes.edgecolor": GRID, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.2,
})

os.environ.setdefault("MLFLOW_TRACKING_URI", f"http://localhost:{os.environ.get('MLFLOW_PORT', '5001')}")
from mlflow import MlflowClient

models, limits = champions(MlflowClient()).artifacts, load_settings(CONFIG).thresholds
run = simulate(load_config("configs/plant.yaml", "configs/scenarios/attacks.yaml", seed=41))
rows = sorted(build_rows(load_reference("configs/plant.yaml"), [e for _, e in run.telemetry + run.modbus]),
              key=lambda row: (row.start, row.plc_id))
table = pa.Table.from_pylist(
    [{"run_id": "", "window_start": r.start, "plc_id": r.plc_id, **r.features} for r in rows], SCHEMA)
plc, start = np.array([r.plc_id for r in rows]), np.array([r.start for r in rows])
traffic, residual = m1.score(models["m1"], table), m2.score(models["m2"], table)

figure, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True, height_ratios=[1.1, 1.4, 1, 1])
figure.subplots_adjust(hspace=0.42, left=0.08, right=0.98, top=0.9, bottom=0.06)
figure.suptitle("One simulated day: four attacks, seven incidents", x=0.08, ha="left", fontsize=14, weight="bold")

# The trigger, as in ingestion/trigger.py: an incident is a group of windows in which an input fired.
fired = np.array([bool(rules(r.features)) for r in rows]) | (traffic >= limits.m1)
for sensor, limit in limits.m2.items():
    fired |= (plc == m2.SENSOR_COLUMNS[sensor][0]) & (residual[:, m2.SENSORS.index(sensor)] >= limit)
top, names = axes[0], sorted(set(plc))
for y, name in enumerate(names):
    mine = np.flatnonzero(plc == name)
    flagged, incident = group_alarms(plc[mine], plc[mine], start[mine].astype("datetime64[us]"), fired[mine])
    for number in np.unique(incident):
        first, last = (start[mine][flagged[incident == number][i]] for i in (0, -1))
        true = any(a.target_plc == name and a.start_ts < last + timedelta(seconds=30) and a.end_ts > first
                   for a in run.attacks)
        top.plot(first, y, "o" if true else "X", color=BLUE if true else ORANGE, markersize=9, markeredgecolor="white",
                 label="incident with an attack" if true else "false alarm")
handles = dict(zip(*reversed(top.get_legend_handles_labels())))
top.legend(handles.values(), handles, loc="lower right", bbox_to_anchor=(1, 1.2), ncols=2, frameon=False)
top.set(yticks=range(len(names)), yticklabels=names, ylim=(-0.6, len(names) - 0.4))
top.invert_yaxis()

for ax, name, score, limit, title in (
        (axes[1], None, traffic, limits.m1, "M1: how unusual the traffic is, highest of the three PLCs"),
        *((ax, m2.SENSOR_COLUMNS[s][0], residual[:, m2.SENSORS.index(s)], limits.m2[s], f"M2: gap to the predicted {what}")
          for ax, s, what in zip(axes[2:], m2.ALARM_SENSORS, ("chlorine at PLC-2, mg/L", "pressure at PLC-3, bar")))):
    if name is None:
        x, y = start[plc == "PLC-1"], score.reshape(-1, 3).max(axis=1)
    else:
        x, y = start[plc == name], score[plc == name]
    ax.plot(x, y, color=BLUE)
    ax.axhline(limit, color=ORANGE, linestyle="--")
    ax.annotate("threshold", (1, limit), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                color=TEXT, fontsize=9, ha="right")
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)

for attack in run.attacks:
    for ax in axes:
        # A scan or a flood takes a minute, too short to see on a day, so every band has at least 6 minutes.
        middle, half = attack.start_ts + (attack.end_ts - attack.start_ts) / 2, max(
            (attack.end_ts - attack.start_ts) / 2, timedelta(minutes=3))
        ax.axvspan(middle - half, middle + half, color=BAND, zorder=0)
    top.text(middle, 1.04, attack.attack_type.value.replace("_", "\n"), color=MUTED, ha="center", va="bottom", fontsize=9,
             transform=top.get_xaxis_transform())
axes[-1].xaxis.set_major_locator(mdates.HourLocator(interval=2))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
axes[-1].set_xlim(start[0], start[-1])
figure.savefig(OUT / "05-scores-of-the-day.png", dpi=130)
