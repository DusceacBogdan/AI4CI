"""Unit tests for the event schemas (Milestone 2, week 1)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from common.schemas import (
    AttackRecord,
    AttackType,
    FunctionCode,
    ModbusEvent,
    Stage,
    TelemetryEvent,
)

T0 = datetime(2026, 12, 1, 8, 0, 0, tzinfo=timezone.utc)


def telemetry(**overrides):
    base = dict(
        ts=T0,
        seq=1,
        stage="storage",
        plc_id="PLC-3",
        pump_on=True,
        tank_level_m=3.42,
        outflow_lps=18.7,
        pressure_bar=2.1,
    )
    base.update(overrides)
    return base


def modbus(**overrides):
    base = dict(
        ts=T0,
        txn_id="a91f",
        src_ip="10.0.1.20",
        dst_plc="PLC-2",
        function_code=6,
        register=40012,
        value=55,
        status="ok",
    )
    base.update(overrides)
    return base


# --- Telemetry ---------------------------------------------------------------


def test_valid_storage_event_parses():
    event = TelemetryEvent(**telemetry())
    assert event.stage is Stage.STORAGE
    assert event.schema_version == 1


@pytest.mark.parametrize(
    "stage, plc, fields",
    [
        ("intake", "PLC-1", {"inflow_lps": 20.0, "pressure_bar": 1.8}),
        ("dosing", "PLC-2", {"inflow_lps": 20.0, "chlorine_mg_l": 0.5, "ph": 7.2}),
        ("storage", "PLC-3", {"tank_level_m": 3.0, "outflow_lps": 19.0, "pressure_bar": 2.0}),
    ],
)
def test_each_stage_accepts_its_own_fields(stage, plc, fields):
    event = TelemetryEvent(ts=T0, seq=0, stage=stage, plc_id=plc, pump_on=False, **fields)
    assert event.plc_id == plc


def test_wrong_plc_for_stage_is_rejected():
    with pytest.raises(ValidationError, match="controlled by PLC-3"):
        TelemetryEvent(**telemetry(plc_id="PLC-1"))


def test_field_from_another_stage_is_rejected():
    with pytest.raises(ValidationError, match="does not report: chlorine_mg_l"):
        TelemetryEvent(**telemetry(chlorine_mg_l=0.4))


def test_missing_stage_field_is_rejected():
    with pytest.raises(ValidationError, match="missing: tank_level_m"):
        TelemetryEvent(**telemetry(tank_level_m=None))


def test_out_of_range_reading_is_rejected():
    with pytest.raises(ValidationError):
        TelemetryEvent(**telemetry(tank_level_m=-1.0))


def test_ph_above_14_is_rejected():
    with pytest.raises(ValidationError):
        TelemetryEvent(ts=T0, seq=0, stage="dosing", plc_id="PLC-2", pump_on=True,
                       inflow_lps=20.0, chlorine_mg_l=0.5, ph=15.0)


def test_naive_timestamp_is_rejected():
    with pytest.raises(ValidationError, match="timezone"):
        TelemetryEvent(**telemetry(ts=datetime(2026, 12, 1, 8, 0, 0)))


def test_timestamp_is_normalized_to_utc():
    bucharest = timezone(timedelta(hours=2))
    event = TelemetryEvent(**telemetry(ts=datetime(2026, 12, 1, 10, 0, tzinfo=bucharest)))
    assert event.ts == T0
    assert event.ts.tzinfo == timezone.utc


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        TelemetryEvent(**telemetry(temperature_c=12.0))


def test_wrong_schema_version_is_rejected():
    with pytest.raises(ValidationError):
        TelemetryEvent(**telemetry(schema_version=2))


def test_negative_seq_is_rejected():
    with pytest.raises(ValidationError):
        TelemetryEvent(**telemetry(seq=-1))


def test_json_round_trip():
    event = TelemetryEvent(**telemetry())
    assert TelemetryEvent.model_validate_json(event.model_dump_json()) == event


# --- Modbus ------------------------------------------------------------------


def test_valid_write_parses():
    event = ModbusEvent(**modbus())
    assert event.function_code is FunctionCode.WRITE_SINGLE_REGISTER
    assert event.is_write


def test_valid_read_parses():
    event = ModbusEvent(**modbus(function_code=3, value=None))
    assert not event.is_write


def test_write_without_value_is_rejected():
    with pytest.raises(ValidationError, match="must carry a value"):
        ModbusEvent(**modbus(value=None))


def test_read_with_value_is_rejected():
    with pytest.raises(ValidationError, match="must not carry a value"):
        ModbusEvent(**modbus(function_code=3, value=10))


def test_unknown_function_code_is_rejected():
    with pytest.raises(ValidationError):
        ModbusEvent(**modbus(function_code=5))


def test_unknown_plc_is_rejected():
    with pytest.raises(ValidationError, match="unknown PLC"):
        ModbusEvent(**modbus(dst_plc="PLC-9"))


def test_invalid_ip_is_rejected():
    with pytest.raises(ValidationError):
        ModbusEvent(**modbus(src_ip="10.0.1.300"))


@pytest.mark.parametrize("register", [-1, 65536])
def test_register_out_of_range_is_rejected(register):
    with pytest.raises(ValidationError):
        ModbusEvent(**modbus(register=register))


def test_modbus_json_round_trip():
    event = ModbusEvent(**modbus())
    assert ModbusEvent.model_validate_json(event.model_dump_json()) == event


def test_register_keeps_its_wire_name():
    event = ModbusEvent(**modbus())
    assert event.register_address == 40012
    assert '"register":40012' in event.model_dump_json()


# --- Attack registry ---------------------------------------------------------


def attack(**overrides):
    base = dict(
        attack_id="atk-001",
        run_id="seed-26",
        attack_type="sensor_spoofing",
        start_ts=T0,
        end_ts=T0 + timedelta(minutes=20),
        target_plc="PLC-3",
    )
    base.update(overrides)
    return base


def test_valid_attack_record_parses():
    record = AttackRecord(**attack())
    assert record.attack_type is AttackType.SENSOR_SPOOFING
    assert record.parameters == {}


def test_attack_end_before_start_is_rejected():
    with pytest.raises(ValidationError, match="end_ts must be after"):
        AttackRecord(**attack(end_ts=T0 - timedelta(seconds=1)))


def test_unknown_attack_type_is_rejected():
    with pytest.raises(ValidationError):
        AttackRecord(**attack(attack_type="phishing"))
