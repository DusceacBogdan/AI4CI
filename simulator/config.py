"""Load configs/plant.yaml into typed, validated settings."""

from __future__ import annotations

import re
from datetime import time, timezone
from ipaddress import IPv4Address
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from common.schemas import MEASUREMENT_FIELDS, STAGE_FIELDS, Stage
from simulator.plant import BY_NAME

_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(value) -> int:
    """Seconds from '90s', '30m', '2h', '1d' or a plain number of seconds."""
    match = re.fullmatch(r"(\d+)([smhd]?)", str(value).strip())
    if not match:
        raise ValueError(f"bad duration {value!r}, expected e.g. 90s, 30m, 2h, 1d")
    return int(match[1]) * _UNITS[match[2] or "s"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PlantParams(_Strict):
    tank_area_m2: float = Field(gt=0)
    tank_height_m: float = Field(gt=0)
    initial_level_m: float = Field(ge=0)
    demand_base_lps: float = Field(gt=0)
    demand_daily_amplitude: float = Field(ge=0, lt=1)
    seasonal_multiplier: float = Field(gt=0)
    demand_noise_lps: float = Field(ge=0)
    chlorine_lag_s: float = Field(gt=0)

    @model_validator(mode="after")
    def _level_fits(self) -> "PlantParams":
        if self.initial_level_m > self.tank_height_m:
            raise ValueError("initial_level_m is above tank_height_m")
        return self


class Drift(_Strict):
    stage: Stage
    measurement: str
    per_hour: float

    @model_validator(mode="after")
    def _reported_by_stage(self) -> "Drift":
        if self.measurement not in STAGE_FIELDS[self.stage]:
            raise ValueError(f"stage {self.stage.value} does not report {self.measurement}")
        return self


class TelemetryParams(_Strict):
    noise_std: dict[str, float]
    drift: Optional[Drift] = None  # slow calibration drift on one sensor, off when null

    @field_validator("noise_std")
    @classmethod
    def _known_fields(cls, value: dict[str, float]) -> dict[str, float]:
        unknown = sorted(set(value) - MEASUREMENT_FIELDS)
        if unknown:
            raise ValueError(f"unknown measurements: {', '.join(unknown)}")
        return value


class TrafficParams(_Strict):
    hmi_poll_s: float = Field(gt=0)
    hmi_jitter_s: float = Field(ge=0)
    hmi_exception_rate: float = Field(ge=0, le=1)  # reads answered "PLC busy", no effect on the plant
    operator_writes_per_hour_day: float = Field(ge=0)
    operator_writes_per_hour_night: float = Field(ge=0)
    day_hours: tuple[int, int]  # day shift is [start, end) in UTC hours

    @field_validator("day_hours")
    @classmethod
    def _day_hours(cls, value: tuple[int, int]) -> tuple[int, int]:
        if not 0 <= value[0] < value[1] <= 24:
            raise ValueError("day_hours must be [start, end] with 0 <= start < end <= 24")
        return value


class Imperfections(_Strict):
    jitter_s: float = Field(ge=0)
    loss: float = Field(ge=0, le=1)
    duplicate: float = Field(ge=0, le=1)


class Asset(_Strict):
    ip: IPv4Address
    role: Literal["hmi", "operator_station", "engineering_workstation"]
    name: str


class PlannedChange(_Strict):
    setpoint: str  # register name from simulator.plant.REGISTERS
    value: int

    @field_validator("setpoint")
    @classmethod
    def _known_setpoint(cls, value: str) -> str:
        if value not in BY_NAME:
            raise ValueError(f"unknown setpoint {value!r}")
        return value


WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


class MaintenanceWindow(_Strict):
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


class Config(_Strict):
    seed: int
    start: AwareDatetime
    duration: int = Field(gt=0)  # seconds; the YAML may say 2h, 30m, ...
    plant: PlantParams
    safe_bands: dict[Stage, dict[str, tuple[float, float]]]
    telemetry: TelemetryParams
    traffic: TrafficParams
    imperfections: Imperfections
    assets: list[Asset]
    maintenance: list[MaintenanceWindow] = []

    @field_validator("start")
    @classmethod
    def _utc(cls, value):
        return value.astimezone(timezone.utc)

    @field_validator("duration", mode="before")
    @classmethod
    def _duration(cls, value):
        return parse_duration(value)

    @field_validator("safe_bands")
    @classmethod
    def _bands(cls, value):
        for stage, bands in value.items():
            for name, (lo, hi) in bands.items():
                if name not in STAGE_FIELDS[stage]:
                    raise ValueError(f"stage {stage.value} does not report {name}")
                if lo >= hi:
                    raise ValueError(f"band for {stage.value} {name} must have low < high")
        return value

    @model_validator(mode="after")
    def _roles_present(self) -> "Config":
        missing = {"hmi", "operator_station", "engineering_workstation"} - {a.role for a in self.assets}
        if missing:
            raise ValueError(f"asset inventory has no {', '.join(sorted(missing))}")
        return self

    def ip(self, role: str) -> str:
        """IP of the first asset with this role."""
        return next(str(a.ip) for a in self.assets if a.role == role)


def load_config(path, **overrides) -> Config:
    """Read the YAML file; overrides that are not None replace top-level keys."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    raw.update({key: value for key, value in overrides.items() if value is not None})
    return Config.model_validate(raw)
