"""Ask M3 which attack each incident of a run is: python docs/demo/live-detection/classify.py RUN

M3 is asked about every window with an alert, and the answer in which the window looks least normal counts. The decision
layer will do the same. Needs the model server and the variables of .env. It connects as app_role, without the labels.
"""

import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parents[3]))
from features.windows import FEATURE_VERSION
from ingestion.storage import connect
from models.m3 import NEEDED

run = sys.argv[1]
db = connect("app_role", "APP_DB_PASSWORD")
rows = [{"window_start": start.isoformat(), "plc_id": plc, "features": features} for start, plc, features in db.execute(
    "SELECT window_start, plc_id, features FROM window_features WHERE run_id = %s ORDER BY 1, 2", (run,))]
last_row = {row["window_start"]: i for i, row in enumerate(rows)}  # of each window

print(f"{'opened':10}{'PLC':8}{'alerts':>6}   M3 says")
for plc, starts in db.execute("SELECT plc_id, array_agg(window_start ORDER BY window_start) FROM alerts"
                              " WHERE run_id = %s GROUP BY incident_id, plc_id ORDER BY min(window_start)", (run,)):
    answers = []
    for start in starts:
        end = last_row[start.isoformat()] + 1
        response = requests.post("http://127.0.0.1:8020/classify", timeout=5, json={
            "feature_version": FEATURE_VERSION, "from_run_start": end < 3 * NEEDED,
            "rows": rows[max(0, end - 3 * NEEDED):end]})
        response.raise_for_status()
        answers.append(response.json()["probabilities"][plc])
    least_normal = min(answers, key=lambda answer: answer["normal"])
    name = max(least_normal, key=least_normal.get)
    print(f"{starts[0]:%H:%M:%S}  {plc:8}{len(starts):6}   {name} ({least_normal[name]:.2f})")
