"""The model server: M1, M2 and M3 for the newest window of a run (Milestone 2, sections 5.3 and 5.4).

The caller sends the feature rows of the latest windows. The server keeps nothing but the champions of the model
registry, and has no access to the database or to labels. docs/briefs/model-server.md describes the endpoints.
"""

from __future__ import annotations

from datetime import datetime, timezone
from itertools import pairwise
from math import isfinite
from threading import Lock
from typing import Annotated, Optional

import pyarrow as pa
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat

from features.windows import FEATURE_VERSION, WINDOW
from models import EMPTY, SCHEMA, m1, m2, m3
from models.m2 import PLCS, SENSOR_COLUMNS
from models.registry import champions, explain

M2_NEEDED = m2.AVERAGED + 1  # windows: a residual also needs the window before


class Row(BaseModel):
    model_config = ConfigDict(extra="forbid")
    window_start: Annotated[AwareDatetime, Field(ge=datetime(1970, 1, 1, tzinfo=timezone.utc),
                                                 lt=datetime(9000, 1, 1, tzinfo=timezone.utc))]
    plc_id: str
    features: dict[str, Optional[FiniteFloat]]


class Rows(BaseModel):
    """The rows of the latest windows of one run, in any order."""

    model_config = ConfigDict(extra="forbid")
    feature_version: int
    from_run_start: bool = False  # true: these are all windows since the start of the run
    rows: list[Row] = Field(min_length=1, max_length=m3.NEEDED * len(PLCS))


def to_table(body: Rows, needed: int) -> pa.Table:
    """The rows, sorted by window and PLC. Raises ValueError if the models would give a wrong answer for them."""
    if body.feature_version != FEATURE_VERSION:
        raise ValueError(f"the rows have feature version {body.feature_version}, this server needs {FEATURE_VERSION}")
    rows = sorted(body.rows, key=lambda row: (row.window_start, row.plc_id))
    windows = sorted({row.window_start for row in rows})
    if [(row.window_start, row.plc_id) for row in rows] != [(start, plc) for start in windows for plc in PLCS]:
        raise ValueError(f"every window needs one row of each PLC ({', '.join(PLCS)})")
    for before, after in pairwise(windows):
        if after - before != WINDOW:
            raise ValueError(f"no window follows {before.isoformat()}, but there is one at {after.isoformat()}")
    if len(windows) < needed and not body.from_run_start:
        raise ValueError(f"the last {needed} windows are needed, not {len(windows)}. "
                         "Set from_run_start if the run has no more")
    for row in rows:
        where, empty = f"{row.plc_id} at {row.window_start.isoformat()}", EMPTY[row.plc_id]
        if wrong := row.features.keys() ^ empty.keys():
            raise ValueError(f"{where}: missing or unknown features: {', '.join(sorted(wrong))}")
        if wrong := [name for name, value in row.features.items() if value is None and empty[name] is not None]:
            raise ValueError(f"{where}: no value for {', '.join(wrong)}")
    return pa.Table.from_pylist(
        [{"run_id": "", "window_start": row.window_start, "plc_id": row.plc_id, **row.features} for row in rows],
        SCHEMA)


def one_line(text: str) -> str:
    """An error for an answer. It can quote a name from the request, with any character and of any length."""
    return " ".join(text.split()).encode("ascii", "backslashreplace").decode()[:300]


def number(value: float) -> Optional[float]:
    """JSON has no NaN and no infinity."""
    return float(value) if isfinite(value) else None


def create_app(client) -> FastAPI:
    """The server with the champions that this MLflow client finds. Raises ValueError if it cannot load all of them."""
    app = FastAPI(title="Model server")
    serving, loading = champions(client), Lock()

    @app.exception_handler(RequestValidationError)
    def malformed(_, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0]  # one line, without the whole request
        return JSONResponse({"detail": one_line(f"{'.'.join(map(str, first['loc']))}: {first['msg']}")}, 422)

    def answer(body: Rows, versions: dict[str, int], *names: str) -> dict:
        newest = max(row.window_start for row in body.rows).astimezone(timezone.utc)
        return {"window_start": newest, "model_versions": {name: versions[name] for name in names}}

    def accept(body: Rows, needed: int) -> pa.Table:
        try:
            return to_table(body, needed)
        except ValueError as exc:
            raise HTTPException(422, one_line(str(exc))) from None

    # The two are async so that they run one after the other. In parallel threads they slow each other down: with 4
    # callers, the median of /score was 84 ms instead of 52. /reload runs in a thread, so scoring goes on.
    @app.post("/score")
    async def score(body: Rows) -> dict:
        """M1 and M2, for every window. Needs the last 5 windows. A score at its threshold or above is an alarm."""
        versions, artifacts = serving  # read once: a reload can replace it at any moment
        table = accept(body, M2_NEEDED)
        residuals = m2.score(artifacts["m2"], table)[-len(PLCS):]
        return {
            **answer(body, versions, "m1", "m2"),
            "m1_scores": dict(zip(PLCS, m1.score(artifacts["m1"], table[-len(PLCS):]).tolist())),
            "m2_residuals": {sensor: number(residuals[PLCS.index(plc), i])
                             for i, (sensor, (plc, _)) in enumerate(SENSOR_COLUMNS.items())},
            "thresholds": {"m1": number(artifacts["m1"]["threshold"]),
                           "m2": {sensor: number(value) for sensor, value in artifacts["m2"]["thresholds"].items()}},
        }

    @app.post("/classify")
    async def classify(body: Rows) -> dict:
        """M3, for windows with an alert. Needs the last 41 windows."""
        versions, artifacts = serving
        table = accept(body, m3.NEEDED)
        probabilities = m3.predict_proba(artifacts["m3"], table, m2.score(artifacts["m2"], table))[-len(PLCS):]
        return {
            **answer(body, versions, "m2", "m3"),
            "probabilities": {plc: dict(zip(artifacts["m3"]["classes"], row))
                              for plc, row in zip(PLCS, probabilities.tolist())},
        }

    @app.get("/models")
    def models() -> dict:
        return {"model_versions": serving.versions}

    @app.post("/reload")
    def reload() -> dict:
        """Load the champions again. If one cannot be loaded, all models in use stay."""
        nonlocal serving
        with loading:  # or a slow reload could put older models back
            try:
                serving = champions(client)
            except Exception as exc:
                raise HTTPException(503, f"nothing was reloaded, the models in use stay: {explain(exc)}") from None
            return {"model_versions": serving.versions}

    return app
