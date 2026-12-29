"""Tests for the detection metrics and the baselines. Every expected value is worked out by hand."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pytest

from etl.snapshots import Snapshot, make_table, write_snapshot
from evaluation import baselines
from evaluation.baselines import (
    ANY_COMMAND, PLAN_RULES, SETPOINT, detection_table, main, majority_class, persistence, static_rules,
)
from evaluation.metrics import detection_metrics, longest_false_alarm_min
from features.windows import Row
from tests.test_attacks import ROOT
from tests.test_etl import record
from tests.test_features import at

PLCS = ("PLC-1", "PLC-2", "PLC-3")


def snapshot(attacks=(), windows=60, runs=("run",), **values) -> Snapshot:
    """Runs with this many windows. values: feature -> {(PLC, window): value}, the same in every run."""
    tables = []
    for run_id in runs:
        rows = [Row(at(30 * i), plc, {name: v[plc, i] for name, v in values.items() if (plc, i) in v})
                for plc in PLCS for i in range(windows)]
        tables.append(make_table(run_id, rows, [a for a in attacks if a.run_id == run_id]))
    return Snapshot(pa.concat_tables(tables), list(attacks), {})


def flags(snap: Snapshot, *flagged) -> np.ndarray:
    """flagged: (run, PLC, window) of every flagged row."""
    return np.array([(r["run_id"], r["plc_id"], (r["window_start"] - at(0)).seconds // 30) in flagged
                     for r in snap.table.select(["run_id", "plc_id", "window_start"]).to_pylist()])


# Alarms and attacks

@pytest.mark.parametrize("flagged, alarms", [
    ([], 0),
    ([("run", "PLC-1", 0), ("run", "PLC-1", 11)], 1),  # 10 unflagged windows between them
    ([("run", "PLC-1", 0), ("run", "PLC-1", 12)], 2),  # 11
    ([("run", "PLC-1", 0), ("run", "PLC-1", 9), ("run", "PLC-1", 18)], 1),  # each gap counts, not the length
    ([("run", "PLC-1", 5), ("run", "PLC-2", 5)], 2),
    ([("run", "PLC-3", 59), ("second", "PLC-3", 0)], 2),
])
def test_flagged_windows_with_short_gaps_are_one_alarm(flagged, alarms):
    snap = snapshot(runs=("run", "second"))
    result = detection_metrics(snap, flags(snap, *flagged))
    assert (result["alarms"], result["false_alarms"]) == (alarms, alarms)
    assert result["false_alarms_per_day"] == pytest.approx(alarms * 24)  # 2 runs of 30 minutes are 1/24 day


def test_metrics_per_attack_event():
    attacks = [
        record(310, 340, "command_flood", number=1),  # PLC-2, windows 10 and 11
        record(910, 1000, "reconnaissance", number=2),  # windows 30 to 33
        record(1000, 1300, "reconnaissance", "PLC-3", number=3),  # windows 33 to 43
    ]
    snap = snapshot(attacks)
    result = detection_metrics(snap, flags(
        snap,
        ("run", "PLC-2", 11), ("run", "PLC-2", 13),  # starts in the flood and goes on after it: not false
        ("run", "PLC-1", 11),  # another PLC: false
        ("run", "PLC-2", 28), ("run", "PLC-2", 32), ("run", "PLC-2", 33),  # starts before the scan: not false
        ("run", "PLC-3", 32), ("run", "PLC-3", 44),  # just before and just after the scan of PLC-3: two false alarms
        ("run", "PLC-3", 57),  # one more
    ))
    assert (result["attacks"], result["detected"], result["event_recall"]) == (3, 2, 2 / 3)
    assert (result["alarms"], result["false_alarms"], result["alarm_precision"]) == (6, 4, 2 / 6)
    assert result["per_type"] == {
        "command_flood": {"attacks": 1, "detected": 1, "median_time_to_detect_s": 360 - 310},
        "reconnaissance": {"attacks": 2, "detected": 1, "median_time_to_detect_s": 990 - 910}}
    # Attack-free rows: PLC-1 60. PLC-2 without 10, 11 and 12 to 21 (until 640), without 30 to 43 (until 1300): 34.
    # PLC-3 without 33 to 53 (until 1600): 39. Flagged ones: PLC-1 11, PLC-2 28, PLC-3 32 and 57.
    assert result["flagged_share_of_attack_free_rows"] == pytest.approx(4 / (60 + 34 + 39))


def test_the_time_to_detect_is_the_median_of_the_detected_attacks():
    snap = snapshot([record(0, 299, number=1), record(600, 899, number=2), record(1200, 1499, number=3)])
    result = detection_metrics(snap, flags(snap, ("run", "PLC-2", 0), ("run", "PLC-2", 21), ("run", "PLC-2", 45)))
    assert result["per_type"]["command_flood"]["median_time_to_detect_s"] == 60  # of 30, 60 and 180


def test_the_longest_false_alarm_goes_from_its_first_to_its_last_flagged_window():
    snap = snapshot([record(910, 1000)], runs=("run", "second"))  # PLC-2, windows 30 to 33 of the first run
    attacked = [("run", "PLC-2", i) for i in (10, 20, 30, 40, 50)]  # the longest alarm, but it holds the attack
    assert longest_false_alarm_min(snap, flags(snap, *attacked)) == 0
    one = [*attacked, ("second", "PLC-2", 59)]
    assert longest_false_alarm_min(snap, flags(snap, *one)) == 0.5
    several = [*one, *(("run", "PLC-1", i) for i in (0, 8, 19, 31))]  # windows 0 to 19, and 31 on its own
    assert longest_false_alarm_min(snap, flags(snap, *several)) == 10


def test_a_detector_that_flags_everything_is_exposed_by_the_flagged_share():
    snap = snapshot([record(310, 340)])
    result = detection_metrics(snap, np.ones(180, bool))
    assert result["event_recall"] == 1 and result["alarms"] == 3 and result["false_alarms"] == 2
    assert result["flagged_share_of_attack_free_rows"] == 1


def test_a_table_without_attacks():
    snap = snapshot()
    text = detection_table({"nothing": detection_metrics(snap, np.zeros(180, bool)),
                            "one": detection_metrics(snap, flags(snap, ("run", "PLC-1", 3)))})
    assert text.splitlines()[2:] == ["| nothing | none | none | 0.0 | 0.00% |", "| one | none | 0.00 | 48.0 | 0.56% |"]


def test_there_must_be_one_flag_per_row():
    with pytest.raises(ValueError):
        detection_metrics(snapshot(), np.ones(60, bool))


# Baselines

def test_static_rules(monkeypatch):
    monkeypatch.chdir(ROOT)
    snap = snapshot(
        windows=5,
        chlorine_mg_l_last={("PLC-2", 0): 1.0, ("PLC-2", 1): 1.01, ("PLC-2", 2): 0.19},  # band 0.2 to 1.0
        pressure_bar_last={("PLC-1", 0): 0.1, ("PLC-3", 0): 1.4, ("PLC-3", 1): 1.5},  # band only at the storage
        unknown_source_commands={(plc, i): float(plc == "PLC-1" and i in (1, 3, 4)) for plc in PLCS for i in range(5)},
        writes_single={(plc, i): float(plc == "PLC-1" and i in (2, 3)) for plc in PLCS for i in range(5)},
        writes_multiple={(plc, i): float(plc == "PLC-1" and i == 4) for plc in PLCS for i in range(5)},
        sp_dosing_rate_sp={("PLC-2", 0): 45, ("PLC-2", 1): 65, ("PLC-2", 3): 66, ("PLC-2", 4): 44},  # operators: 45 to 65
        sp_pressure_sp={("PLC-3", 0): 230, ("PLC-3", 2): 231},  # 200 to 230
        sp_intake_pump_mode={("PLC-1", 0): 2},  # operators do not change it, so it has no range
    )
    outside = {("run", "PLC-2", 1), ("run", "PLC-2", 2), ("run", "PLC-3", 0)}
    writes = {("run", "PLC-1", 3), ("run", "PLC-1", 4)}
    rules = static_rules(snap)
    assert (rules["Outside the safe band only"] == flags(snap, *outside)).all()
    assert (rules["Write from an unknown address only"] == flags(snap, *writes)).all()
    assert (rules[PLAN_RULES] == flags(snap, *outside, *writes)).all()
    assert (rules[ANY_COMMAND] == flags(snap, *writes, ("run", "PLC-1", 1))).all()
    assert (rules[SETPOINT] == flags(snap, ("run", "PLC-2", 3), ("run", "PLC-2", 4), ("run", "PLC-3", 2))).all()


def test_persistence_error():
    # Two runs of 14 windows. An attack on PLC-3 in window 0 of the first one, so windows 0 to 10 are not free, and
    # one in window 13 of the second one.
    level = {("PLC-3", i): float(i * i) for i in range(14)}
    del level["PLC-3", 12]  # no reading
    attacks = [record(1, 5, plc="PLC-3"), record(395, 400, plc="PLC-3", run_id="second")]
    snap = snapshot(attacks, windows=14, runs=("run", "second"), tank_level_m_mean=level,
                    **{f"{name}_mean": {(plc, i): 1.0 for plc in PLCS for i in range(14)}
                       for name in ("inflow_lps", "outflow_lps", "pressure_bar", "chlorine_mg_l", "ph")})
    results = {(r["plc_id"], r["sensor"]): r["mae"] for r in persistence(snap)}
    assert len(results) == 8 and results["PLC-1", "inflow_lps"] == {1: 0, 2: 0, 10: 0}
    # i^2 to (i + h)^2 is h (2 i + h). First run: free are 11 and 13 (12 has no reading). Second run: 0 to 11.
    first, second = {1: [], 2: [48], 10: []}, {
        1: [2 * i + 1 for i in range(11)], 2: [4 * i + 4 for i in range(10)], 10: [100, 120]}
    for h in (1, 2, 10):
        errors = first[h] + second[h]
        assert results["PLC-3", "tank_level_m"][h] == pytest.approx(sum(errors) / len(errors))


def test_majority_class():
    validation = snapshot([record(0, 299)], windows=20)  # 10 of 60 rows are flood
    result = majority_class(snapshot(), validation)
    assert result["prediction"] == "normal"
    assert result["confusion_matrix"] == [[50, 0, 0, 0, 0], [0] * 5, [0] * 5, [0] * 5, [10, 0, 0, 0, 0]]
    assert result["macro_f1"] == pytest.approx(2 * 50 / (2 * 50 + 10) / 5)

    assert majority_class(validation, validation)["prediction"] == "normal"  # 50 rows against 10

    only_flood = snapshot([record(0, 1799, plc=plc, number=i) for i, plc in enumerate(PLCS)])
    result = majority_class(only_flood, validation)
    assert result["prediction"] == "command_flood" and result["macro_f1"] == pytest.approx(2 * 10 / (2 * 10 + 50) / 5)


def test_a_missing_snapshot_is_a_one_line_error_with_the_command(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        main([])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and err.count("\n") == 1
    assert "python -m etl split train validation validation_known_source" in err


def test_a_stored_run_in_the_place_of_a_split_is_a_one_line_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(baselines, "SNAPSHOTS", tmp_path)
    for name in baselines.SNAPSHOT_NAMES:
        source = {"run_ids": [name]} if name == "validation" else {"split": name, "seeds": [1], "run_ids": ["run"]}
        write_snapshot(tmp_path / name, snapshot(windows=1).table, [], source)
    with pytest.raises(SystemExit) as exit_info:
        main([])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and err.count("\n") == 1
    assert "validation is not the snapshot of the split validation" in err


@pytest.mark.parametrize("key", ["seeds", "git_commit", "run_ids"])
def test_a_manifest_that_lacks_a_key_is_a_one_line_error_before_any_work(tmp_path, monkeypatch, capsys, key):
    monkeypatch.setattr(baselines, "SNAPSHOTS", tmp_path)
    for name in baselines.SNAPSHOT_NAMES:
        source = {"split": name, "seeds": [1], "run_ids": ["run"]}
        write_snapshot(tmp_path / name, snapshot(windows=1).table, [], source)
    assert list(baselines.load_snapshots(tmp_path)) == list(baselines.SNAPSHOT_NAMES)
    path = tmp_path / "validation/manifest.json"
    path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != key}))
    monkeypatch.setattr(baselines, "evaluate", lambda *_: pytest.fail("the work has started"))
    with pytest.raises(SystemExit) as exit_info:
        main([])
    err = capsys.readouterr().err
    assert exit_info.value.code == 2 and err.count("\n") == 1 and f"validation/manifest.json lacks {key}" in err


def test_ctrl_c_exits_with_130(monkeypatch, capsys):
    def interrupt(folder):
        raise KeyboardInterrupt

    monkeypatch.setattr(baselines, "load_snapshots", interrupt)
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 130 and capsys.readouterr().err == "interrupted\n"
