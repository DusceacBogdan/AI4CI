"""Validator: one Redis entry in, a typed event or a reason for quarantine out."""

from __future__ import annotations

from typing import Union

from pydantic import ValidationError

from common.schemas import MODBUS_STREAM, TELEMETRY_STREAM, ModbusEvent, TelemetryEvent
from features.windows import Event

MODELS = {TELEMETRY_STREAM: TelemetryEvent, MODBUS_STREAM: ModbusEvent}
MAX_EVENT = 4096  # bytes, a normal event has about 200; also the characters kept of a quarantined payload
MAX_RUN_ID = 128  # characters
MAX_REASON = 200


def clean(raw: bytes, limit: int) -> str:
    """Text that PostgreSQL can always store: valid UTF-8, no NUL, at most limit characters."""
    return raw[:4 * limit].decode("utf-8", "replace").replace("\0", "\ufffd")[:limit]


def validate(stream: str, fields: dict[bytes, bytes]) -> Union[Event, str]:
    """The event of one stream entry, or a short reason why it is rejected."""
    for name in ("run_id", "event"):
        if name.encode() not in fields:
            return f"missing field {name}"
    run_id = clean(fields[b"run_id"], MAX_RUN_ID)
    if not run_id or not run_id.isprintable() or run_id.encode() != fields[b"run_id"]:
        return f"run_id: must be 1 to {MAX_RUN_ID} printable characters in UTF-8"
    if len(fields[b"event"]) > MAX_EVENT:
        return f"event: longer than {MAX_EVENT} bytes"
    try:
        return MODELS[stream].model_validate_json(fields[b"event"], strict=True)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))[:50] or 'event'}: {e['msg']}" for e in exc.errors())
        return clean(problems.encode(), MAX_REASON)


def payload(fields: dict[bytes, bytes]) -> str:
    """What to keep of a rejected entry: the event as it came, or all fields if it has none."""
    raw = fields.get(b"event")
    if raw is None:
        raw = b", ".join(name + b"=" + value for name, value in fields.items())
    return clean(raw, MAX_EVENT)
