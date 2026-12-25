"""Reference data: the asset inventory and the maintenance schedule (Milestone 2, section 2.6).

Both live in configs/plant.yaml. The simulator reads the whole file; everything
else reads only these two keys, with load_reference().
"""

from __future__ import annotations

from datetime import time
from ipaddress import IPv4Address
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from common.registers import BY_NAME


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Asset(Strict):
    ip: IPv4Address
    role: Literal["hmi", "operator_station", "engineering_workstation"]
    name: str


class PlannedChange(Strict):
    setpoint: str  # register name from common.registers.REGISTERS
    value: int

    @field_validator("setpoint")
    @classmethod
    def _known_setpoint(cls, value: str) -> str:
        if value not in BY_NAME:
            raise ValueError(f"unknown setpoint {value!r}")
        return value


WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


class MaintenanceWindow(Strict):
    """A recurring window: every listed weekday from start to end (HH:MM UTC, same day)."""

    start: time
    end: time
    weekdays: list[Literal[WEEKDAYS]] = list(WEEKDAYS)
    changes: list[PlannedChange] = []

    @field_validator("start", "end", mode="before")
    @classmethod
    def _hh_mm(cls, value):
        if not isinstance(value, str):  # YAML reads an unquoted 20:00 as the number 1200
            raise ValueError(f"time of day must be a quoted 'HH:MM' string, got {value!r}")
        return value

    @model_validator(mode="after")
    def _ends_after_start(self) -> "MaintenanceWindow":
        if self.end <= self.start:
            raise ValueError("maintenance window must end after it starts")
        return self


class Reference(Strict):
    assets: list[Asset]
    maintenance: list[MaintenanceWindow] = []


def read_yaml(path) -> dict:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} is not a YAML mapping")
    return raw


def load_reference(path) -> Reference:
    raw = read_yaml(path)
    return Reference.model_validate({key: raw[key] for key in Reference.model_fields if key in raw})
