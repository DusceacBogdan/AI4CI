"""Plant physics and the PLC register map (Milestone 2, section 2.1).

Three stages, one PLC each: intake (PLC-1) fills the storage tank through the
dosing stage (PLC-2), and the storage stage (PLC-3) pumps water out to meet
demand. Every setpoint lives in a holding register, so a Modbus write changes
what the physics does on the next step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np

from common.schemas import FunctionCode, ModbusStatus, Stage


@dataclass(frozen=True)
class Register:
    plc: str
    address: int
    name: str
    lo: int  # writes outside [lo, hi] are rejected with a Modbus exception
    hi: int
    default: int
    operator_range: Optional[tuple[int, int]] = None  # values operators pick in normal work


# The holding register map, defined once. Raw 16-bit values; units in comments.
REGISTERS: tuple[Register, ...] = (
    Register("PLC-1", 40001, "intake_pump_mode", 0, 2, 1),  # 0 off, 1 auto (level control), 2 manual on
    Register("PLC-1", 40002, "intake_flow_sp", 100, 600, 350, (320, 380)),  # 0.1 L/s
    Register("PLC-1", 40003, "level_start_sp", 50, 550, 250, (230, 270)),  # cm, pump starts at or below
    Register("PLC-1", 40004, "level_stop_sp", 50, 550, 400, (380, 420)),  # cm, pump stops at or above
    Register("PLC-2", 40011, "dosing_pump_mode", 0, 1, 1),  # 0 off, 1 on (only doses while water flows)
    Register("PLC-2", 40012, "dosing_rate_sp", 0, 200, 55, (45, 65)),  # g/h of chlorine
    Register("PLC-3", 40021, "outflow_pump_mode", 0, 1, 1),  # 0 off, 1 on
    Register("PLC-3", 40022, "pressure_sp", 100, 400, 210, (200, 230)),  # 0.01 bar
)
BY_ADDRESS = {(r.plc, r.address): r for r in REGISTERS}
BY_NAME = {r.name: r for r in REGISTERS}

MIN_PUMP_LEVEL_M = 0.2  # outflow pump stops below this level (dry-run protection)
DEMAND_NOISE_TAU_S = 600.0  # correlation time of the demand noise


def demand_profile(plant, start: datetime, n: int, rng: np.random.Generator) -> np.ndarray:
    """Water demand in L/s for each second of the run.

    A daily sine (lowest at 00:00 UTC, highest at 12:00) times the seasonal
    multiplier, plus slow random wander (an Ornstein-Uhlenbeck process whose
    standard deviation is demand_noise_lps).
    """
    seconds_of_day = start.hour * 3600 + start.minute * 60 + start.second
    hours = (seconds_of_day + np.arange(n)) / 3600.0
    mean = (
        plant.demand_base_lps
        * plant.seasonal_multiplier
        * (1 + plant.demand_daily_amplitude * np.sin(2 * np.pi * (hours - 6) / 24))
    )
    shocks = rng.normal(0.0, plant.demand_noise_lps * math.sqrt(2 / DEMAND_NOISE_TAU_S), n)
    wander = np.empty(n)
    w = 0.0
    for i, shock in enumerate(shocks.tolist()):
        w += -w / DEMAND_NOISE_TAU_S + shock
        wander[i] = w
    return np.maximum(mean + wander, 0.0)


class Plant:
    """True process state. update() runs the PLC logic, advance() integrates."""

    def __init__(self, params):
        self.p = params
        self.setpoints = {r.name: r.default for r in REGISTERS}
        self.safe_mode: set[str] = set()  # PLCs whose setpoints are frozen
        self.level = params.initial_level_m
        self.intake_on = params.initial_level_m <= self.setpoints["level_start_sp"] / 100
        # Start chlorine at its steady state for the default setpoints.
        self.chlorine = self.setpoints["dosing_rate_sp"] / 3.6 / (self.setpoints["intake_flow_sp"] / 10)
        self.update(0.0)

    def handle(self, plc: str, function_code: FunctionCode, register: int, value: Optional[int]) -> ModbusStatus:
        """Apply one Modbus request.

        Unknown registers, out-of-range writes and writes to a PLC in safe mode have no effect.
        """
        reg = BY_ADDRESS.get((plc, register))
        if reg is None:
            return ModbusStatus.EXCEPTION
        if function_code.is_write:
            if plc in self.safe_mode or value is None or not reg.lo <= value <= reg.hi:
                return ModbusStatus.EXCEPTION
            self.setpoints[reg.name] = value
        return ModbusStatus.OK

    def enter_safe_mode(self, plc: str) -> None:
        """Put the PLC's setpoints at their safe values (the register defaults) and freeze them."""
        self.setpoints.update({r.name: r.default for r in REGISTERS if r.plc == plc})
        self.safe_mode.add(plc)

    def update(self, demand_lps: float) -> None:
        """PLC logic: pump states and flows from the current level and setpoints."""
        s = self.setpoints
        mode = s["intake_pump_mode"]
        if mode == 0:
            self.intake_on = False
        elif mode == 2:
            self.intake_on = True
        elif self.level <= s["level_start_sp"] / 100:
            self.intake_on = True
        elif self.level >= s["level_stop_sp"] / 100:
            self.intake_on = False
        self.inflow = s["intake_flow_sp"] / 10 if self.intake_on else 0.0
        self.dosing_on = s["dosing_pump_mode"] == 1 and self.inflow > 0
        self.outflow_on = s["outflow_pump_mode"] == 1 and self.level > MIN_PUMP_LEVEL_M
        share = self.p.safe_mode_output if self.safe_mode else 1.0  # safe mode cuts water output
        self.outflow = demand_lps * share if self.outflow_on else 0.0

    def advance(self, dt: float) -> None:
        """Integrate tank level (mass balance) and chlorine (first-order lag)."""
        if self.inflow > 0:  # with no flow the water in the dosing line is still
            dose_mg_s = self.setpoints["dosing_rate_sp"] / 3.6 if self.dosing_on else 0.0
            target = dose_mg_s / self.inflow
            self.chlorine += (target - self.chlorine) * (1 - math.exp(-dt / self.p.chlorine_lag_s))
        self.level += (self.inflow - self.outflow) / 1000 * dt / self.p.tank_area_m2
        self.level = min(max(self.level, 0.0), self.p.tank_height_m)

    def readings(self) -> dict[Stage, tuple[bool, dict[str, float]]]:
        """True values per stage: (pump_on, measurements)."""
        if self.outflow_on:  # the outflow pump holds the pressure setpoint; tank head helps a little
            storage_pressure = self.setpoints["pressure_sp"] / 100 + 0.02 * (self.level - 3.0)
        else:  # static head only, 0.0981 bar per metre of water
            storage_pressure = 0.0981 * self.level
        return {
            Stage.INTAKE: (self.intake_on, {
                "inflow_lps": self.inflow,
                "pressure_bar": 0.3 + 0.06 * self.inflow,  # pump discharge rises with flow
            }),
            Stage.DOSING: (self.dosing_on, {
                "inflow_lps": self.inflow,
                "chlorine_mg_l": self.chlorine,
                "ph": 7.1 + 0.25 * self.chlorine,  # hypochlorite nudges pH up
            }),
            Stage.STORAGE: (self.outflow_on, {
                "tank_level_m": self.level,
                "outflow_lps": self.outflow,
                "pressure_bar": storage_pressure,
            }),
        }
