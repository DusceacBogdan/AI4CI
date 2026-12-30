"""Command line: python -m models [--port 8020]. Serves the champions of the model registry. See the README."""

from __future__ import annotations

import argparse
import socket

import uvicorn

from models.registry import mlflow_session
from models.server import create_app


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m models", description="Serve the champions of M1, M2 and M3 on 127.0.0.1 until Ctrl-C.")
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args(argv)
    with mlflow_session(parser):
        from mlflow import MlflowClient

        app = create_app(MlflowClient())
        try:
            sock = socket.create_server(("127.0.0.1", args.port))
        except (OSError, OverflowError) as exc:
            raise ValueError(f"cannot serve on port {args.port}: {exc}") from None
        print(f"model server on http://127.0.0.1:{sock.getsockname()[1]}", flush=True)
        uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[sock])


if __name__ == "__main__":
    main()
