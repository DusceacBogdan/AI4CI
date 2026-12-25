"""Event schemas shared by the simulator, ingestion and offline ETL.

These models are the ingestion contract described in Milestone 2, section 2.
The simulator produces events that satisfy them, and the validator rejects
anything that does not (rejected events go to the quarantine table).

Ground-truth labels (AttackRecord) never travel through the event streams.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from ipaddress import IPv4Address
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = 1

# Redis stream names (Milestone 2, section 2.7)
TELEMETRY_STREAM = "telemetry.raw"
MODBUS_STREAM = "modbus.raw"


class Stage(str, Enum):
    INTAKE = "intake"
    DOSING = "dosing"
    STORAGE = "storage"


# Each stage is controlled by exactly one PLC (Milestone 2, section 2.1).
PLC_FOR_STAGE: dict[Stage, str] = {
    Stage.INTAKE: "PLC-1",
    Stage.DOSING: "PLC-2",
    Stage.STORAGE: "PLC-3",
}
PLC_IDS = frozenset(PLC_FOR_STAGE.values())

# Measurements each stage reports. Any other measurement must be null.
STAGE_FIELDS: dict[Stage, frozenset[str]] = {
    Stage.INTAKE: frozenset({"inflow_lps", "pressure_bar"}),
    Stage.DOSING: frozenset({"inflow_lps", "chlorine_mg_l", "ph"}),
    Stage.STORAGE: frozenset({"tank_level_m", "outflow_lps", "pressure_bar"}),
}
MEASUREMENT_FIELDS = frozenset().union(*STAGE_FIELDS.values())


FIRST_TS, END_TS = datetime(1971, 1, 1, tzinfo=timezone.utc), datetime(9999, 1, 1, tzinfo=timezone.utc)


def _require_utc(value: datetime) -> datetime:
    """Reject naive timestamps and normalize aware ones to UTC.

    Only the years 1971 to 9998 in UTC pass, so that adding or subtracting a
    window or a time zone never overflows.
    """
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    if not FIRST_TS <= value < END_TS:
        raise ValueError("timestamp is out of range")
    return value.astimezone(timezone.utc)


class _Event(BaseModel):
    # Unknown fields are an error: a silent extra field usually means the
    # producer and consumer disagree on the schema.
    model_config = ConfigDict(extra="forbid", frozen=True)

    ts: datetime
    schema_version: Literal[1] = SCHEMA_VERSION

    _utc = field_validator("ts")(_require_utc)


class TelemetryEvent(_Event):
    """Stream A: one sensor reading per stage every 5 seconds."""

    seq: int = Field(ge=0, le=2**63 - 1, description="Per-stage counter for dedupe and loss detection")
    stage: Stage
    plc_id: str
    pump_on: bool

    tank_level_m: Optional[float] = Field(default=None, ge=0, le=20)
    inflow_lps: Optional[float] = Field(default=None, ge=0, le=500)
    outflow_lps: Optional[float] = Field(default=None, ge=0, le=500)
    chlorine_mg_l: Optional[float] = Field(default=None, ge=0, le=20)
    ph: Optional[float] = Field(default=None, ge=0, le=14)
    pressure_bar: Optional[float] = Field(default=None, ge=0, le=20)

    @model_validator(mode="after")
    def _check_stage_consistency(self) -> "TelemetryEvent":
        expected_plc = PLC_FOR_STAGE[self.stage]
        if self.plc_id != expected_plc:
            raise ValueError(
                f"stage {self.stage.value} is controlled by {expected_plc}, not {self.plc_id}"
            )

        allowed = STAGE_FIELDS[self.stage]
        unexpected = sorted(
            name for name in MEASUREMENT_FIELDS - allowed if getattr(self, name) is not None
        )
        if unexpected:
            raise ValueError(
                f"stage {self.stage.value} does not report: {', '.join(unexpected)}"
            )

        missing = sorted(name for name in allowed if getattr(self, name) is None)
        if missing:
            raise ValueError(f"stage {self.stage.value} is missing: {', '.join(missing)}")
        return self


class FunctionCode(int, Enum):
    READ_HOLDING_REGISTERS = 3
    WRITE_SINGLE_REGISTER = 6
    WRITE_MULTIPLE_REGISTERS = 16

    @property
    def is_write(self) -> bool:
        return self is not FunctionCode.READ_HOLDING_REGISTERS


class ModbusStatus(str, Enum):
    OK = "ok"
    EXCEPTION = "exception"


class ModbusEvent(_Event):
    """Stream B: one record per Modbus transaction, event-driven and bursty.

    The register is stored as ``register_address`` because ``register`` is a
    reserved name on pydantic models; on the wire it is still ``register``.
    """

    model_config = ConfigDict(
        extra="forbid", frozen=True, validate_by_name=True, validate_by_alias=True,
        serialize_by_alias=True,
    )

    txn_id: str = Field(min_length=1, max_length=64, pattern=r"^[ -~]+$")  # printable ASCII
    src_ip: IPv4Address
    dst_plc: str
    function_code: FunctionCode
    register_address: int = Field(alias="register", ge=0, le=65535)
    value: Optional[int] = Field(default=None, ge=0, le=65535)
    status: ModbusStatus

    @field_validator("dst_plc")
    @classmethod
    def _known_plc(cls, value: str) -> str:
        if value not in PLC_IDS:
            raise ValueError(f"unknown PLC {value!r}")
        return value

    @model_validator(mode="after")
    def _check_value(self) -> "ModbusEvent":
        if self.function_code.is_write and self.value is None:
            raise ValueError("write commands must carry a value")
        if not self.function_code.is_write and self.value is not None:
            raise ValueError("read commands must not carry a value")
        return self

    @property
    def is_write(self) -> bool:
        return self.function_code.is_write


class AttackType(str, Enum):
    RECONNAISSANCE = "reconnaissance"
    MALICIOUS_SETPOINT = "malicious_setpoint"
    SENSOR_SPOOFING = "sensor_spoofing"
    COMMAND_FLOOD = "command_flood"


class AttackRecord(BaseModel):
    """Ground truth for one injected attack.

    Written by the simulator straight to ground_truth.attack_registry.
    It is never published on an event stream and never used as a model input.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    attack_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    attack_type: AttackType
    start_ts: datetime
    end_ts: datetime
    target_plc: str
    src_ip: Optional[IPv4Address] = None
    parameters: dict = Field(default_factory=dict)

    _utc = field_validator("start_ts", "end_ts")(_require_utc)

    @field_validator("target_plc")
    @classmethod
    def _known_plc(cls, value: str) -> str:
        if value not in PLC_IDS:
            raise ValueError(f"unknown PLC {value!r}")
        return value

    @model_validator(mode="after")
    def _check_interval(self) -> "AttackRecord":
        if self.end_ts <= self.start_ts:
            raise ValueError("end_ts must be after start_ts")
        return self
