"""Tests for actions on a running simulation and the control API (Milestone 2, week 3)."""

from __future__ import annotations

import socket

import httpx
import pytest
import redis
from fastapi.testclient import TestClient

from common.registers import REGISTERS
from common.schemas import FunctionCode, ModbusStatus
from simulator.__main__ import main
from simulator.control import create_app, serve
from simulator.run import Simulation
from simulator.traffic import Command
from tests.test_simulator import CLEAN, CONFIG, FakeRedis, config

HMI, OPERATOR = "10.0.1.10", "10.0.1.20"
STATE_KEYS = {"run_id", "sim_time", "blocked_sources", "safe_mode_plcs"}


def advance(sim: Simulation, until: int) -> list:
    return [item for _ in range(until - sim.t) for item in sim.step()]


def write(t: float, register: int, value: int, plc: str) -> Command:
    return Command(t, f"w-{t}", OPERATOR, plc, FunctionCode.WRITE_SINGLE_REGISTER, register, value)


def test_block_source_drops_its_commands_and_nothing_else_changes():
    cfg = config(duration="40m", traffic__operator_writes_per_hour_day=60)
    free, blocked = Simulation(cfg), Simulation(cfg)
    expected, got = advance(free, 600), advance(blocked, 600)
    blocked.block_source(HMI)
    blocked.block_source(HMI)  # twice is fine
    expected, got = expected + advance(free, 1200), got + advance(blocked, 1200)
    blocked.unblock_source(HMI)
    expected, got = expected + advance(free, 2400), got + advance(blocked, 2400)

    def dropped(event) -> bool:
        return str(getattr(event, "src_ip", "")) == HMI and 600 <= (event.ts - cfg.start).total_seconds() < 1200

    assert sum(dropped(e) for _, _, e in expected) > 800
    # Same events with the same arrival times (loss, delay, duplicates), minus the dropped ones.
    assert got == [item for item in expected if not dropped(item[2])]


def test_blocked_write_has_no_effect_on_the_plant():
    sim = Simulation(config(duration="5m", maintenance=[], traffic__operator_writes_per_hour_day=0),
                     [write(60.5, 40012, 150, "PLC-2"), write(120.5, 40012, 160, "PLC-2")])
    sim.block_source(OPERATOR)
    advance(sim, 100)
    assert sim.plant.setpoints["dosing_rate_sp"] == 55
    sim.unblock_source(OPERATOR)
    advance(sim, 130)
    assert sim.plant.setpoints["dosing_rate_sp"] == 160


def test_safe_mode_freezes_setpoints_and_lowers_the_output():
    cfg = config(duration="10m", maintenance=[], traffic__operator_writes_per_hour_day=0,
                 traffic__hmi_exception_rate=0, imperfections=CLEAN)
    writes = [write(50.5, 40012, 150, "PLC-2"), write(150.5, 40012, 160, "PLC-2"),
              write(160.5, 40022, 220, "PLC-3"), write(350.5, 40012, 65, "PLC-2")]
    sim, normal = Simulation(cfg, writes), Simulation(cfg, writes)
    advance(sim, 100), advance(normal, 100)
    assert sim.plant.setpoints["dosing_rate_sp"] == 150
    assert sim.plant.outflow == normal.plant.outflow
    sim.set_plc_safe_mode("PLC-2")
    sim.set_plc_safe_mode("PLC-2")
    events = [e for _, _, e in advance(sim, 300) if hasattr(e, "txn_id")]
    advance(normal, 300)
    safe = {r.name: r.default for r in REGISTERS if r.plc == "PLC-2"}
    assert {name: sim.plant.setpoints[name] for name in safe} == safe
    assert sim.plant.outflow == pytest.approx(cfg.plant.safe_mode_output * normal.plant.outflow)
    assert {e.txn_id: e.status for e in events if e.is_write} == {
        "w-150.5": ModbusStatus.EXCEPTION, "w-160.5": ModbusStatus.OK}  # PLC-3 still accepts writes
    assert all(e.status == ModbusStatus.OK for e in events if not e.is_write)

    sim.clear_plc_safe_mode("PLC-2")
    advance(sim, 340), advance(normal, 340)
    assert sim.plant.setpoints["dosing_rate_sp"] == 55  # safe value stays until the next write
    assert sim.plant.outflow == normal.plant.outflow
    advance(sim, 360)
    assert sim.plant.setpoints["dosing_rate_sp"] == 65


def test_releasing_one_source_or_plc_keeps_the_others():
    sim = Simulation(config(duration="1m"))
    for plc, ip in (("PLC-1", HMI), ("PLC-2", OPERATOR)):
        sim.set_plc_safe_mode(plc)
        sim.block_source(ip)
    sim.clear_plc_safe_mode("PLC-1")
    sim.unblock_source(HMI)
    assert sim.plant.safe_mode == {"PLC-2"} and sim.blocked == {OPERATOR}


def test_api_actions_validate_input_and_can_be_repeated():
    sim = Simulation(config(duration="5m"))
    api = TestClient(create_app(sim))
    for _ in range(2):
        assert api.post("/actions/block_source", json={"src_ip": HMI}).json()["blocked_sources"] == [HMI]
        assert api.post("/actions/set_plc_safe_mode", json={"plc_id": "PLC-3"}).json()["safe_mode_plcs"] == ["PLC-3"]
    assert sim.blocked == {HMI} and sim.plant.safe_mode == {"PLC-3"}
    for _ in range(2):
        assert api.delete(f"/actions/block_source/{HMI}").json()["blocked_sources"] == []
        assert api.delete("/actions/set_plc_safe_mode/PLC-3").json()["safe_mode_plcs"] == []
    bad = [
        api.post("/actions/block_source", json={"src_ip": "10.0.1"}), api.post("/actions/block_source", json={}),
        api.post("/actions/block_source", json={"src_ip": "::1"}), api.delete("/actions/block_source/hmi"),
        api.post("/actions/block_source", json={"src_ip": 5}), api.post("/actions/block_source", json={"src_ip": True}),
        api.post("/actions/set_plc_safe_mode", json={"plc_id": "PLC-9"}),
        api.delete("/actions/set_plc_safe_mode/PLC-9"),
    ]
    assert [r.status_code for r in bad] == [422] * len(bad)
    assert not sim.blocked and not sim.plant.safe_mode


def test_api_never_shows_plant_values_attacks_or_labels():
    attacks = [{"type": "sensor_spoofing", "start": "10m", "duration": "6m"}]
    sim = Simulation(config(duration="20m", imperfections=CLEAN, attacks=attacks))
    advance(sim, 700)  # in the middle of the attack
    api = TestClient(create_app(sim))
    replies = [
        api.get("/state"), api.post("/actions/block_source", json={"src_ip": OPERATOR}),
        api.delete(f"/actions/block_source/{OPERATOR}"),
        api.post("/actions/set_plc_safe_mode", json={"plc_id": "PLC-2"}),
        api.delete("/actions/set_plc_safe_mode/PLC-2"),
    ]
    assert all(r.status_code == 200 and set(r.json()) == STATE_KEYS for r in replies)
    assert replies[0].json() == {
        "run_id": sim.run_id, "sim_time": "2026-12-01T08:11:40Z", "blocked_sources": [], "safe_mode_plcs": []}
    assert {route.path for route in api.app.routes if "GET" in route.methods} == {
        "/state", "/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}


def test_api_is_served_from_a_thread_until_the_run_ends():
    port, sim = free_port(), Simulation(config(duration="5m"))
    with serve(sim, port):
        assert httpx.post(f"http://127.0.0.1:{port}/actions/block_source", json={"src_ip": HMI}).status_code == 200
        with pytest.raises(OSError):  # a busy port is an error, not a silent failure in the thread
            serve(sim, port).__enter__()
    assert sim.blocked == {HMI}
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"http://127.0.0.1:{port}/state")


def test_api_listens_on_this_computer_only(monkeypatch):
    def create_server(address):
        assert address == ("127.0.0.1", 8010)
        raise OSError  # so the test opens no port

    monkeypatch.setattr(socket, "create_server", create_server)
    with pytest.raises(OSError):
        serve(Simulation(config(duration="1m")), 8010).__enter__()


def free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as s:
        return s.getsockname()[1]


URL = "redis://:top-secret@localhost:6379/0"


def cli(*args) -> None:
    main(["--config", str(CONFIG), "--duration", "1m", "--speed", "0", *map(str, args)])


def test_cli_serves_the_control_api_during_the_run_and_never_prints_the_redis_url(monkeypatch, capsys):
    port, replies = free_port(), []

    class CallsTheApi(FakeRedis):
        def xadd(self, stream, fields):
            super().xadd(stream, fields)
            if len(self.entries) == 1:
                replies.append(httpx.post(f"http://127.0.0.1:{port}/actions/block_source", json={"src_ip": HMI}))

    client = CallsTheApi()
    monkeypatch.setattr(redis.Redis, "from_url", lambda url: client)
    cli("--redis", URL, "--control-port", port, "--run-id", "r1")
    assert replies[0].json()["blocked_sources"] == [HMI]
    assert sum(HMI in f["event"] for _, f in client.entries) < 10  # about 90 in a minute without the block
    out = capsys.readouterr().out
    assert out.startswith("run r1: ") and "secret" not in out and "redis://" not in out
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"http://127.0.0.1:{port}/state")


@pytest.mark.parametrize("when", ["ping", "xadd", "url", "option", "out"])
def test_cli_failures_are_one_line_exit_2_and_do_not_show_the_url(when, monkeypatch, tmp_path, capsys):
    def broken(*args):
        raise redis.ConnectionError("Error 61 connecting to localhost:6379.\nConnection refused.")

    args = ["--redis", URL]
    if when in ("ping", "xadd"):
        client = FakeRedis()
        setattr(client, when, broken)
        monkeypatch.setattr(redis.Redis, "from_url", lambda url: client)
    elif when == "url":
        args = ["--redis", "redis://:top-secret/x@localhost:6379/0"]  # redis-py quotes a part of this one
    elif when == "option":
        args = ["--redis", f"{URL}?nope=top-secret"]
    else:
        (tmp_path / "file").write_text("")
        args = ["--out", tmp_path / "file"]
    with pytest.raises(SystemExit) as exit_info:
        cli(*args)
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and err.startswith("error: ") and err.count("\n") == 1
    assert "secret" not in err


@pytest.mark.parametrize("port", ["0", "65536", "-1", "x"])
def test_control_port_must_be_a_port(port, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli("--redis", URL, f"--control-port={port}")
    assert exit_info.value.code == 2 and "1 to 65535" in capsys.readouterr().err


def test_control_port_needs_redis(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["--config", str(CONFIG), "--out", str(tmp_path), "--control-port", "8010"])
    assert "--control-port needs --redis" in capsys.readouterr().err
