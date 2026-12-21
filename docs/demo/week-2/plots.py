"""Charts of what Simulator v1 produces, for the week 2 demo.

Run from the repository root:
    .venv/bin/python docs/demo/week-2/plots.py
Needs matplotlib (not a project dependency).
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import yaml

OUT = Path(__file__).parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f1f1f1"

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
})


def run(seed, duration, tmp):
    out = Path(tmp) / f"s{seed}-{duration}"
    subprocess.run([sys.executable, "-m", "simulator", "--config", "configs/plant.yaml",
                    "--seed", str(seed), "--duration", duration, "--out", str(out)],
                   check=True, capture_output=True)
    read = lambda name: [json.loads(l) for l in (out / name).open()]
    return read("telemetry.jsonl"), read("modbus.jsonl")


def series(events, stage, field):
    rows = sorted({e["seq"]: e for e in events if e["stage"] == stage}.values(),
                  key=lambda e: e["ts"])
    return (np.array([np.datetime64(e["ts"][:-1]) for e in rows]),
            np.array([e[field] for e in rows], dtype=float))


cfg = yaml.safe_load(open("configs/plant.yaml"))
bands = cfg["safe_bands"]

with tempfile.TemporaryDirectory() as tmp:
    tel, mod = run(7, "1d", tmp)
    _, mod7 = run(7, "7d", tmp)

eng = [np.datetime64(e["ts"][:-1]) for e in mod if e["function_code"] == 16]

# 1. One simulated day of the plant.
fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
t, level = series(tel, "storage", "tank_level_m")
axes[0].axhspan(*bands["storage"]["tank_level_m"], color=BAND, zorder=0)
axes[0].plot(t, level, color=BLUE)
axes[0].set_ylabel("Tank level (m)")
axes[0].set_title("One simulated day, seed 7 (shaded: safe band from configs/plant.yaml)",
                  loc="left", color=TEXT)

ti, inflow = series(tel, "intake", "inflow_lps")
to, outflow = series(tel, "storage", "outflow_lps")
axes[1].plot(ti, inflow, color=BLUE, linewidth=1.0, label="Intake inflow (pump on/off by level)")
axes[1].plot(to, outflow, color=ORANGE, label="Storage outflow (daily demand)")
axes[1].set_ylabel("Flow (L/s)")
axes[1].legend(loc="upper left", frameon=False, ncol=2)

tc, chlorine = series(tel, "dosing", "chlorine_mg_l")
axes[2].axhspan(*bands["dosing"]["chlorine_mg_l"], color=BAND, zorder=0)
axes[2].plot(tc, chlorine, color=AQUA, linewidth=1.0)
for x in eng:
    axes[2].axvline(x, color=MUTED, linestyle="--", linewidth=0.8)
axes[2].text(eng[0], 0.98, "  engineering writes (maintenance)", color=MUTED,
             transform=axes[2].get_xaxis_transform(), va="top")
axes[2].set_ylabel("Chlorine (mg/L)")
axes[2].set_ylim(0.15, 0.7)
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
axes[2].set_xlabel("Simulated time (UTC)")
fig.tight_layout()
fig.savefig(OUT / "07-plant-one-day.png", dpi=150)

# 2. Writes have a physical effect: chlorine around the 08:15 dosing setpoint change.
first = eng[0]
win = (tc > first - np.timedelta64(10, "m")) & (tc < first + np.timedelta64(25, "m"))
fig, ax = plt.subplots(figsize=(11, 3.6))
off = win & (np.interp(tc.astype("int64"), ti.astype("int64"), inflow) == 0)
ax.fill_between(tc, 0, 1, where=off, color=BAND, transform=ax.get_xaxis_transform(), zorder=0)
ax.plot(tc[win], chlorine[win], color=AQUA, marker="o", markersize=3, linewidth=1.0)
ax.axvline(first, color=MUTED, linestyle="--", linewidth=0.8)
ax.text(first, 0.97, "  FC 16 write: dosing_rate_sp 55 -> 60 g/h", color=MUTED,
        transform=ax.get_xaxis_transform(), va="top")
ax.set_title("A Modbus write changes the process: chlorine moves to the new setpoint once\n"
             "flow resumes (shaded: intake pump off, no dosing)", loc="left", color=TEXT)
ax.set_ylabel("Chlorine (mg/L)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
fig.tight_layout()
fig.savefig(OUT / "08-setpoint-response.png", dpi=150)

# 3. Operator writes by hour of day over 7 days (Poisson, higher by day).
hours = [int(e["ts"][11:13]) for e in mod7 if e["function_code"] == 6]
counts = np.bincount(hours, minlength=24) / 7
day0, day1 = cfg["traffic"]["day_hours"]
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.axvspan(day0 - 0.5, day1 - 0.5, color=BAND, zorder=0)
ax.bar(range(24), counts, color=BLUE, width=0.7, zorder=2)
ax.set_xticks(range(0, 24, 2))
ax.set_xlabel("Hour of day (UTC), shaded: day shift")
ax.set_ylabel("Writes per hour")
ax.set_title(f"Operator writes per hour, mean of 7 simulated days, seed 7 "
             f"(config: {cfg['traffic']['operator_writes_per_hour_day']}/h day, "
             f"{cfg['traffic']['operator_writes_per_hour_night']}/h night)", loc="left", color=TEXT)
fig.tight_layout()
fig.savefig(OUT / "09-operator-writes-by-hour.png", dpi=150)
print("wrote", sorted(p.name for p in OUT.glob("0[789]-*.png")))
