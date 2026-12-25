"""Charts of the window features during attacks, for the week 4 demo.

Run from the repository root:
    .venv/bin/python docs/demo/week-4/plots.py
Needs matplotlib (not a project dependency). It simulates the run of the
recording again and builds the rows with features/windows.py, the same code
that ingestion uses. The attack labels only shade the charts.
"""

import json
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
sys.path.insert(0, str(OUT.parents[2]))
from common.reference import load_reference
from features.windows import build_rows
from simulator.config import load_config
from simulator.run import simulate

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f1f1f1"
plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
})

run = simulate(load_config("configs/plant.yaml", "configs/scenarios/attacks.yaml", seed=44, duration="3h"))
rows = build_rows(load_reference("configs/plant.yaml"), [e for _, e in run.telemetry + run.modbus])
plc = {name: [r for r in rows if r.plc_id == name] for name in ("PLC-1", "PLC-2")}
attacks = {a.attack_type.value: a for a in run.attacks}


def line(ax, name, value, **style):
    middle = timedelta(seconds=15)
    ax.plot([r.start + middle for r in plc[name]], [value(r.features) for r in plc[name]], **style)


def shade(ax, kind, label=False):
    a = attacks[kind]
    ax.axvspan(a.start_ts, a.end_ts, color=BAND, zorder=0)
    if label:
        ax.text(a.start_ts + (a.end_ts - a.start_ts) / 2, 1.02, kind.replace("_", "\n"), color=MUTED, ha="center",
                va="bottom", fontsize=9, transform=ax.get_xaxis_transform())


def steady_chlorine(f):
    """mg/L that the setpoint gives once settled: g/h to mg/s, over the flow. None while the pump is off."""
    flow = f["inflow_lps_mean"]
    return f["sp_dosing_rate_sp"] / 3.6 / flow if flow and f["pump_on_mean"] == 1 else None


# 1. Four attacks, four features.
fig, axes = plt.subplots(3, 1, figsize=(11, 7.6), sharex=True)
line(axes[0], "PLC-2", lambda f: f["unknown_source_commands"], color=BLUE)
axes[0].set_ylabel("Commands from\nunknown sources, PLC-2")
line(axes[1], "PLC-1", lambda f: f["registers"], color=BLUE)
axes[1].set_ylabel("Distinct registers\naddressed, PLC-1")
line(axes[2], "PLC-2", lambda f: f["sp_dosing_rate_sp"], color=BLUE, drawstyle="steps-mid")
axes[2].set_ylabel("Dosing setpoint\nin force (g/h), PLC-2")
for ax in axes:
    ax.set_ylim(bottom=0)
    for kind in attacks:
        shade(ax, kind, label=ax is axes[0])
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
axes[2].set_xlabel("Simulated time (UTC)")
fig.suptitle("Window features over 3 hours, seed 44 (shaded: attacks from the registry)", x=0.01, ha="left",
             color=TEXT, fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "09-features-during-attacks.png", dpi=150)

# 2. Spoofing is only visible in the combination of both streams.
spoofing = attacks["sensor_spoofing"]
begin, end = spoofing.start_ts - timedelta(minutes=12), spoofing.end_ts + timedelta(minutes=12)
fig, ax = plt.subplots(figsize=(11, 4.2))
shade(ax, "sensor_spoofing")
line(ax, "PLC-2", steady_chlorine, color=ORANGE, drawstyle="steps-mid", label="Expected from the commands: setpoint in force / flow")
line(ax, "PLC-2", lambda f: f["chlorine_mg_l_mean"], color=AQUA, label="Reported by the sensor")
restored = next(b.start for a, b in zip(plc["PLC-2"], plc["PLC-2"][1:]) if b.start > spoofing.start_ts
                and b.features["sp_dosing_rate_sp"] < a.features["sp_dosing_rate_sp"])
ax.text(restored, 0.49, "  the attacker\n  restores the\n  setpoint", color=MUTED,
        fontsize=9, va="top")
ax.set_xlim(begin, end)
ax.set_ylim(0.3, 0.6)
ax.set_ylabel("Chlorine (mg/L)")
ax.set_xlabel("Simulated time (UTC)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.legend(loc="upper right", frameon=False)
ax.set_title("Sensor spoofing: the setpoint goes up, the reported chlorine does not (shaded: attack)",
             loc="left", color=TEXT)
fig.tight_layout()
fig.savefig(OUT / "10-spoofing-mismatch.png", dpi=150)
print("wrote", sorted(p.name for p in OUT.glob("*-*.png") if p.name[:2] in ("09", "10")))
