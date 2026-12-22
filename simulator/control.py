"""Control API: the online system's way to act on the running plant.

The decision layer calls it (Milestone 2, sections 1 and 3.1). It must never
return true plant values, attack information or labels: with them, finding a
spoofed sensor would be trivial. Everything it returns comes from Simulation.state().
"""

from __future__ import annotations

import socket
import threading
from contextlib import contextmanager
from ipaddress import IPv4Address

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, field_validator

from simulator.config import PlcId
from simulator.run import Simulation


class BlockSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    src_ip: IPv4Address

    @field_validator("src_ip", mode="before")
    @classmethod
    def _text(cls, value):
        if not isinstance(value, str):  # 5 or true would become 0.0.0.5 or 0.0.0.1
            raise ValueError("src_ip must be a string")
        return value


class SafeMode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plc_id: PlcId


def create_app(sim: Simulation) -> FastAPI:
    """Every action applies from the next simulated second, can be repeated, and returns the state."""
    app = FastAPI(title="Simulator control API")

    @app.get("/state")
    def state() -> dict:
        return sim.state()

    @app.post("/actions/block_source")
    def block_source(body: BlockSource) -> dict:
        sim.block_source(str(body.src_ip))
        return sim.state()

    @app.delete("/actions/block_source/{src_ip}")
    def unblock_source(src_ip: IPv4Address) -> dict:
        sim.unblock_source(str(src_ip))
        return sim.state()

    @app.post("/actions/set_plc_safe_mode")
    def set_plc_safe_mode(body: SafeMode) -> dict:
        sim.set_plc_safe_mode(body.plc_id)
        return sim.state()

    @app.delete("/actions/set_plc_safe_mode/{plc_id}")
    def clear_plc_safe_mode(plc_id: PlcId) -> dict:
        sim.clear_plc_safe_mode(plc_id)
        return sim.state()

    return app


@contextmanager
def serve(sim: Simulation, port: int):
    """Serve the API on 127.0.0.1 from a background thread until the block ends."""
    sock = socket.create_server(("127.0.0.1", port))  # here, so a busy port is an error in this thread
    server = uvicorn.Server(uvicorn.Config(create_app(sim), log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        yield
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        sock.close()
