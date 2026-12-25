"""The PLC register map (Milestone 2, section 2.1).

The simulator applies it to the plant. The online services and the ETL need it
too: to name a setpoint and to know its default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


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
