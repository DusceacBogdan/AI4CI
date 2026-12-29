"""M3, the attack classifier: python -m training.m3 (Milestone 2, sections 4.1 and 5.3)

Fits a multi-class HistGradientBoostingClassifier on PLC-agnostic features of train plus 5-fold run-grouped OOF M2
residuals (scaled by attack-free OOF p90), with 1-parameter OOF temperature scaling on triggered rows. Compares M3 with
the simple rules of evaluation/m3.py, logs the run to MLflow and writes docs/results/m3/.
"""

from __future__ import annotations

import tempfile
import time
from math import ceil
from pathlib import Path
from statistics import median
from typing import Optional

import joblib
import numpy as np
import pyarrow as pa
import sklearn
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold

from common.registers import REGISTERS
from common.schemas import STAGE_FIELDS, AttackType
from etl.snapshots import Snapshot, attack_free
from evaluation.baselines import (
    ANY_COMMAND, SETPOINT, SNAPSHOTS, load_snapshots, majority_class, source_lines, sources, static_rules, table,
    write_results,
)
from evaluation.m3 import (
    LATE, MOMENTS, changed_recently, longest_hold, missed_spoofing, per_alarm, reliability, rules,
)
from evaluation.metrics import simulated_days
from features.windows import FEATURE_VERSION, WINDOW
from models import load
from models.m1 import score as m1_score
from models.m2 import ALARM_SENSORS, SENSORS, flag as m2_flag, plant_windows, score as m2_score
from models.m3 import (
    CLASSES, FEATURES, LONGEST, M2_CAP, MODBUS_FEATURES, NEEDED, NORMAL, PROB_CLIP,
    default_operator_ranges, matrix, predict_proba, softmax,
)
from training import m1 as m1_train
from training import m2 as m2_train
from training.command import publish, run_training

CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}
SPLITS = ("train", "sweep", "validation", "validation_known_source", "trial")
MEASURED = ("validation", "validation_known_source", "trial")
PARAMETERS = {
    "max_iter": 200,
    "learning_rate": 0.05,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 0,
}
OOF_FOLDS = 5
RESAMPLES = range(5)
IMPORTANCE_REPEATS = 5
TRAIN_OOF_M2_NORM_TRIGGER = 3.0  # train-only trigger proxy so validation thresholds never leak into M3 calibration
RELIABILITY_BORDERS = (0.05, 0.2, 0.5, 0.8, 0.95)  # of the groups by the probability of an attack
RELIABILITY_OFF = 0.1  # the text names the groups whose mean probability and real share differ by more
F1_APART = 0.005  # the text calls a smaller difference about equal
RULES = {"rules": "Rules", "rules_recent_change": "Rules, second form"}
OUT = Path("docs/results/m3")
EXPERIMENT = "m3"
CHART = "confusion-matrix.png"

UNIQUE_SENSORS = tuple(sorted({s for fields in STAGE_FIELDS.values() for s in fields}))
SETPOINTS = tuple(f"sp_{r.name}" for r in REGISTERS)
TELEMETRY_ONLY = (
    "readings", "telemetry_age_s", "pump_on_mean", "pump_on_last",
    *(f"{s}_mean" for s in UNIQUE_SENSORS),
    *(f"{s}_last" for s in UNIQUE_SENSORS),
)
PUBLISHED = "Fused + M2 (published)"
ABLATIONS = (
    ("Modbus-only (+ raw setpoints)", (*MODBUS_FEATURES, "windows_since_change", *SETPOINTS)),
    ("Telemetry-only (raw sensors)", TELEMETRY_ONLY),
    ("Fused (no M1/M2)", tuple(name for name in FEATURES if name != "m2_alarm_norm")),
    (PUBLISHED, FEATURES),
)


def _subset(snapshot: Snapshot, mask: np.ndarray) -> Snapshot:
    runs = set(np.unique(snapshot.column("run_id")[mask]))
    return Snapshot(snapshot.table.filter(pa.array(mask)), [a for a in snapshot.attacks if a.run_id in runs],
                    snapshot.manifest)


def labels_y(snapshot: Snapshot) -> np.ndarray:
    return np.array([CLASS_INDEX[name] for name in snapshot.column("label")], dtype=int)


def sample_weights(y: np.ndarray) -> np.ndarray:
    """Fourth root of the inverse frequency."""
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    weights = (counts.max() / np.maximum(counts, 1.0)) ** 0.25
    return weights[y]


def brier_multiclass(y_true: np.ndarray, probs: np.ndarray) -> float:
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def oof_signals(train: Snapshot, sweep: Snapshot, n_splits: int = OOF_FOLDS) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Run-grouped out-of-fold M1 and M2 scores on train, plus attack-free OOF p90 residual scales."""
    runs = train.column("run_id")
    n = train.table.num_rows
    folds = min(n_splits, len(np.unique(runs)))
    if folds < 2:
        raise ValueError("oof_signals needs at least 2 distinct runs in train")
    oof_m1 = np.full(n, np.nan, dtype=float)
    oof_m2 = np.full((n, len(SENSORS)), np.nan, dtype=float)
    for tr_idx, va_idx in GroupKFold(n_splits=folds).split(np.zeros(n), groups=runs):
        tr_mask = np.zeros(n, dtype=bool)
        tr_mask[tr_idx] = True
        va_mask = ~tr_mask
        assert not (set(runs[tr_mask]) & set(runs[va_mask])), "run_id overlap between OOF train and val"
        tr_snap, va_snap = _subset(train, tr_mask), _subset(train, va_mask)
        oof_m1[va_mask] = m1_score(m1_train.fit(tr_snap), va_snap.table)
        oof_m2[va_mask] = m2_score(m2_train.fit({"train": tr_snap, "sweep": sweep}), va_snap.table)
    free = attack_free(train)
    scales = {}
    for idx, sensor in enumerate(SENSORS):
        vals = oof_m2[free, idx]
        valid = vals[~np.isnan(vals)]
        scales[sensor] = float(max(np.percentile(valid, 90), 1e-6)) if len(valid) else 1.0
    return oof_m1, oof_m2, scales


def trigger_mask(snapshot: Snapshot, m1_scores: np.ndarray, m1_threshold: float,
                 m2_scores: np.ndarray, m2_thresholds: dict[str, float]) -> np.ndarray:
    """Online trigger condition: unknown IP, setpoint outside operator range, M1 score, or M2 residual."""
    rules = static_rules(snapshot)
    return rules[ANY_COMMAND] | rules[SETPOINT] | (m1_scores >= m1_threshold) | m2_flag(m2_scores, m2_thresholds)


def train_trigger_mask(train: Snapshot, oof_m1: np.ndarray, oof_m2: np.ndarray,
                       m2_scales: dict[str, float]) -> np.ndarray:
    """Train-only trigger proxy using attack-free OOF percentiles, so validation thresholds never leak into fit()."""
    rules = static_rules(train)
    free = attack_free(train)
    m1_thr = float(np.nanpercentile(oof_m1[free], 99.9))
    m2_thrs = {sensor: TRAIN_OOF_M2_NORM_TRIGGER * m2_scales[sensor] for sensor in ALARM_SENSORS}
    return rules[ANY_COMMAND] | rules[SETPOINT] | (oof_m1 >= m1_thr) | m2_flag(oof_m2, m2_thrs)


def _calibrate_temperature(x: np.ndarray, y: np.ndarray, groups: np.ndarray,
                           trig: np.ndarray) -> Optional[float]:
    """Fit 1-parameter positive temperature scaling on OOF triggered rows (strictly order-preserving)."""
    n_groups = len(np.unique(groups))
    if n_groups < 2 or not trig.any() or len(np.unique(y[trig])) < 2:
        return None
    folds = min(OOF_FOLDS, n_groups)
    oof_p = np.zeros((len(y), len(CLASSES)), dtype=float)
    for tr_i, va_i in GroupKFold(n_splits=folds).split(x, y, groups=groups):
        fold_clf = HistGradientBoostingClassifier(**PARAMETERS)
        fold_clf.fit(x[tr_i], y[tr_i], sample_weight=sample_weights(y[tr_i]))
        fold_probs = fold_clf.predict_proba(x[va_i])
        for col_i, cls_idx in enumerate(fold_clf.classes_):
            oof_p[va_i, int(cls_idx)] = fold_probs[:, col_i]
    logits = np.log(np.clip(oof_p[trig], PROB_CLIP, 1.0))
    y_trig = y[trig]
    idx_labels = list(range(len(CLASSES)))

    def nll(temp: float) -> float:
        return float(log_loss(y_trig, softmax(logits / temp), labels=idx_labels))

    result = minimize_scalar(nll, bounds=(0.25, 10.0), method="bounded")
    return float(result.x)


def fit(
    train: Snapshot,
    m2_scores: Optional[np.ndarray],
    m2_scales: Optional[dict[str, float]],
    features: tuple[str, ...] = FEATURES,
    trigger_flags: Optional[np.ndarray] = None,
    resample: Optional[int] = None,
) -> dict:
    """Fit M3 (and optional triggered-window temperature scaling) and return the serializable serving artifact."""
    operator_ranges = default_operator_ranges()
    y_all = labels_y(train)
    x_all = matrix(train.table, features, m2_scores=m2_scores, m2_scales=m2_scales,
                   operator_ranges=operator_ranges, m2_cap=M2_CAP)
    runs_all = train.column("run_id")

    if resample is not None:
        rng = np.random.default_rng(resample)
        days = np.unique(runs_all)
        chosen = rng.choice(days, len(days))
        idx = np.concatenate([np.flatnonzero(runs_all == day) for day in chosen])
        x, y, groups = x_all[idx], y_all[idx], runs_all[idx]
        trig = trigger_flags[idx] if trigger_flags is not None else None
    else:
        x, y, groups, trig = x_all, y_all, runs_all, trigger_flags

    clf = HistGradientBoostingClassifier(**PARAMETERS)
    clf.fit(x, y, sample_weight=sample_weights(y))
    temperature = _calibrate_temperature(x, y, groups, trig) if trig is not None else None
    return {
        "model": clf,
        "temperature": temperature,
        "classes": CLASSES,
        "features": tuple(features),
        "m2_scales": dict(m2_scales) if m2_scales else None,
        "m2_cap": M2_CAP,
        "operator_ranges": operator_ranges,
        "feature_importances": {},
        "feature_version": FEATURE_VERSION,
        "training_rows": int(len(y)),
        "sklearn_version": sklearn.__version__,
    }


def compute_importances(artifact: dict, snapshot: Snapshot, m2_scores: Optional[np.ndarray]) -> dict[str, float]:
    """Permutation feature importance (macro F1 drop) on snapshot, stored in artifact for explainability."""
    x = matrix(
        snapshot.table, artifact["features"], m2_scores=m2_scores,
        m2_scales=artifact.get("m2_scales"), operator_ranges=artifact.get("operator_ranges"),
        m2_cap=artifact.get("m2_cap", M2_CAP),
    )
    y = labels_y(snapshot)
    result = permutation_importance(
        artifact["model"], x, y, scoring="f1_macro", n_repeats=IMPORTANCE_REPEATS, random_state=0,
    )
    order = np.argsort(-result.importances_mean)
    return {artifact["features"][i]: float(result.importances_mean[i]) for i in order}


def evaluate_split(
    artifact: dict,
    snapshot: Snapshot,
    m2_scores: Optional[np.ndarray],
    trigger_flags: np.ndarray,
    probs: Optional[np.ndarray] = None,
) -> dict:
    """All-window, triggered-window, and attack-event metrics for one split."""
    y = labels_y(snapshot)
    if probs is None:
        probs = predict_proba(artifact, snapshot.table, m2_scores=m2_scores)
    pred = probs.argmax(axis=1)
    idx_labels = list(range(len(CLASSES)))

    prec, rec, f1s, sup = precision_recall_fscore_support(y, pred, labels=idx_labels, average=None, zero_division=0)
    per_class = {
        cls: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1s[i]), "support": int(sup[i])}
        for i, cls in enumerate(CLASSES)
    }

    has_trig = bool(trigger_flags.any())
    trig_mf1 = float(f1_score(y[trigger_flags], pred[trigger_flags], labels=idx_labels, average="macro", zero_division=0)) if has_trig else 0.0
    trig_ll = float(log_loss(y[trigger_flags], probs[trigger_flags], labels=idx_labels)) if has_trig else 0.0
    trig_brier = brier_multiclass(y[trigger_flags], probs[trigger_flags]) if has_trig else 0.0

    atk_id = snapshot.column("attack_id")
    plc_col = snapshot.column("plc_id")
    ev_correct = ev_total = 0
    spoof_events: dict[str, dict[str, int]] = {}
    for attack in snapshot.attacks:
        if attack.attack_type is AttackType.SENSOR_SPOOFING:
            bucket = spoof_events.setdefault(attack.target_plc, {"correct": 0, "triggered": 0, "total": 0})
            bucket["total"] += 1
        mask = (atk_id == attack.attack_id) & trigger_flags
        if not mask.any():
            continue
        first_i = int(np.flatnonzero(mask)[0])
        ok = int(pred[first_i] == CLASS_INDEX[attack.attack_type.value])
        ev_correct += ok
        ev_total += 1
        if attack.attack_type is AttackType.SENSOR_SPOOFING:
            spoof_events[attack.target_plc]["correct"] += ok
            spoof_events[attack.target_plc]["triggered"] += 1

    spoof_idx = CLASS_INDEX[AttackType.SENSOR_SPOOFING.value]
    spoof_windows = {}
    for plc_id in sorted(set(plc_col)):
        mask = (y == spoof_idx) & (plc_col == plc_id)
        if mask.any():
            spoof_windows[str(plc_id)] = {
                "recall": float((pred[mask] == spoof_idx).mean()),
                "rows": int(mask.sum()),
            }

    norm_idx = CLASS_INDEX[NORMAL]
    norm_fp = (y == norm_idx) & (pred != norm_idx)
    settle_mask = (~attack_free(snapshot)) & (y == norm_idx)
    maint_mask = (snapshot.column("in_maintenance") > 0) & (y == norm_idx)

    return {
        "macro_f1": float(np.mean(f1s)),
        "log_loss": float(log_loss(y, probs, labels=idx_labels)),
        "brier": brier_multiclass(y, probs),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y, pred, labels=idx_labels).tolist(),
        "triggered": {
            "rows": int(trigger_flags.sum()),
            "macro_f1": trig_mf1,
            "log_loss": trig_ll,
            "brier": trig_brier,
        },
        "events": {"correct": ev_correct, "triggered": ev_total, "total": len(snapshot.attacks)},
        "spoofing_by_plc": {"windows": spoof_windows, "events": spoof_events},
        "normal_false_positives": {
            "total": int(norm_fp.sum()),
            "in_settling": int((norm_fp & settle_mask).sum()),
            "in_maintenance": int((norm_fp & maint_mask).sum()),
        },
    }


def evaluate_rules(snapshot: Snapshot, predicted: np.ndarray, trigger_flags: np.ndarray) -> dict:
    """The measures of evaluate_split() that make sense without probabilities. predicted: the class of every row."""
    certain = np.eye(len(CLASSES))[[CLASS_INDEX[name] for name in predicted]]
    measured = evaluate_split({}, snapshot, None, trigger_flags, probs=certain)
    return {key: measured[key] for key in ("macro_f1", "per_class", "normal_false_positives")}


def _ablation_with_m1(
    train: Snapshot, oof_m1: np.ndarray, oof_m2: np.ndarray, m2_scales: dict[str, float],
    train_trig: np.ndarray, snapshots: dict[str, Snapshot], split_signals: dict,
) -> dict[str, dict]:
    """Offline-only ablation arm adding m1_score without coupling models/m3.py serving API to M1."""
    ranges = default_operator_ranges()
    x_tr = np.column_stack([
        matrix(train.table, FEATURES, m2_scores=oof_m2, m2_scales=m2_scales, operator_ranges=ranges, m2_cap=M2_CAP),
        oof_m1,
    ])
    y_tr = labels_y(train)
    clf = HistGradientBoostingClassifier(**PARAMETERS)
    clf.fit(x_tr, y_tr, sample_weight=sample_weights(y_tr))
    temp = _calibrate_temperature(x_tr, y_tr, train.column("run_id"), train_trig)
    out = {}
    for name in MEASURED:
        s1, s2, trig = split_signals[name]
        x_ev = np.column_stack([
            matrix(snapshots[name].table, FEATURES, m2_scores=s2, m2_scales=m2_scales,
                   operator_ranges=ranges, m2_cap=M2_CAP),
            s1,
        ])
        raw = clf.predict_proba(x_ev)
        probs = np.zeros((len(x_ev), len(CLASSES)), dtype=float)
        present = np.zeros(len(CLASSES), dtype=bool)
        for col_i, cls_idx in enumerate(clf.classes_):
            probs[:, int(cls_idx)] = raw[:, col_i]
            present[int(cls_idx)] = True
        if temp is not None:
            logits = np.full_like(probs, -np.inf)
            logits[:, present] = np.log(np.clip(probs[:, present], PROB_CLIP, 1.0)) / temp
            probs = softmax(logits)
        out[name] = evaluate_split({}, snapshots[name], s2, trig, probs=probs)
    return out


def scoring_time_ms(artifact: dict, m1_artifact: dict, m2_artifact: dict, snapshot: Snapshot,
                    windows: int = 200) -> dict:
    """Median and max time to score the newest 3-PLC window from the rows that serving holds: M3 alone and all three."""
    rows = plant_windows(snapshot.table).rows
    m3_times, all_times = [], []
    for i in range(min(windows, len(rows) - LONGEST)):
        held = snapshot.table.take(rows[i:i + NEEDED].ravel())
        latest = snapshot.table.take(rows[i + LONGEST].ravel())
        t0 = time.perf_counter()
        m1_score(m1_artifact, latest)
        m2_s = m2_score(m2_artifact, held)
        t_m3 = time.perf_counter()
        predict_proba(artifact, held, m2_scores=m2_s)
        t_end = time.perf_counter()
        m3_times.append((t_end - t_m3) * 1000)
        all_times.append((t_end - t0) * 1000)
    if not m3_times:
        raise ValueError(f"scoring_time_ms needs at least {NEEDED} plant windows")
    return {
        "m3_only": {"median": median(m3_times), "max": max(m3_times)},
        "m1_m2_m3": {"median": median(all_times), "max": max(all_times)},
    }


def draw_confusion(matrix_rows: list[list[int]], path: Path) -> bool:
    """Plot a 5x5 confusion matrix heatmap. Returns False if matplotlib is not installed."""
    try:
        import matplotlib
    except ImportError:
        return False
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = np.asarray(matrix_rows, dtype=float)
    row_sums = arr.sum(axis=1, keepdims=True)
    norm = np.divide(arr, row_sums, out=np.zeros_like(arr), where=row_sums > 0)
    labels = [c.replace("_", "\n") for c in CLASSES]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), labels)
    ax.set_yticks(range(len(CLASSES)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("M3 confusion matrix on trial (row-normalized shade, raw counts)")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            color = "white" if norm[i, j] > 0.5 else "#191919"
            ax.text(j, i, f"{int(arr[i, j])}", ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


README = """# M3: attack classifier

{answer} Macro F1 is the mean of the F1 values of the five classes, so a rare class counts as much as normal operation. A difference below {f1_apart} counts as about equal. M3 gives a probability for each class, the rules give none.

**Known limits, from trials before the build.** M3 follows a spoofing attack for about 20 minutes after the setpoint change: in 8 attacks of 60 minutes at PLC-3 (seeds 61 to 68), it called none of the 640 windows from the 40th on spoofing, although M2 flagged all of them. M3 calls slow floods normal: it found none of 120 floods with about 4 to 9 writes per window (seeds 51 to 70), but the rule on the number of writes finds them.

- **All splits.** {all_splits} In `validation_known_source`, scans and floods come from the address of the HMI. `trial` has {days:.0f} days.
- **Classes on `trial`, next to the better form of the rules for each class.** {by_class} The lowest F1 of M3 is that of `{lowest}`: {lowest_f1[f1]:.3f} (precision {lowest_f1[precision]:.3f}, recall {lowest_f1[recall]:.3f}). Precision is the share of right windows among those that M3 gives a class. Recall is the share of the true windows of a class that M3 finds. F1 is their harmonic mean.
- **Alarms with an attack on `trial`: {n_real}.** M3 gives the right class to {named_m3}. For the second form of the rules it is {named_rules}.
- **False alarms on `trial`: {n_false}.** M3 calls an attack: {false_m3}. For the second form of the rules it is {false_rules}.
- **Normal windows of `trial` called an attack.** {normal_called}
- **Spoofing on `trial`, per PLC.** `train` has spoofing at PLC-2 only. {spoofing_by_plc}
- **What the inputs add.** On `trial`, macro F1 is {trial_mf1:.3f} with all inputs of M3, {mod_only_trial:.3f} with `Modbus-only (+ raw setpoints)` and {tel_only_trial:.3f} with `Telemetry-only (raw sensors)`. Input sets whose macro F1 is at least {f1_apart} above that of `{published}`: {sets_above}
- **Probabilities.** Groups of flagged windows on `trial` whose mean probability and real share of attacks differ by more than {off}: {groups_off}.
- **Nothing was chosen on `trial`.** It only compared the two finished versions of M3. The design comes from trials on seeds 41 to 80. The test seeds 26 to 35 are not used.

Written by `python -m training.m3`. All numbers are in [summary.json](summary.json). MLflow run: `{mlflow_run}`, experiment `{experiment}`.

{sources}

## Windows

A window has the class with the highest probability. It is flagged if a static rule, M1 or M2 raises an alarm. "Named at first" counts the attacks to which M3 gives the right class in their first flagged window. Log-loss is the mean of minus the logarithm of the probability of the true class, so a sure mistake costs a lot. The Brier score is the mean squared distance between the probabilities and the truth. Both are 0 for a perfect model.

{split_table}

F1 per class, next to the rules:

{rules_table}

The rules, in this order: more writes than in any attack-free window of `train` are a flood. Commands for more registers than in any of these windows are a scan. A setpoint outside the operator range is a malicious setpoint. An alarm of M2 is spoofing. Anything else is normal. The threshold of M2 was chosen on `validation`, so the rules can look better there than on new days.

In the second form, an alarm of M2 counts only if a setpoint of the PLC changed at most {hold} windows ago. No spoofing attack of `train` held its setpoint for longer.

M3 per class on `trial`:

{per_class_table}

Confusion matrix of M3 on `trial` (rows: true, columns: predicted):

{confusion_table}{chart_block}

## Alarms on `trial`

An alarm is a group of flagged windows, as [metrics.py](../../../evaluation/metrics.py) defines it. M3 and the second form of the rules are asked at three moments, each time about the flagged windows so far. M3 takes the window with the lowest probability of normal. The rules take the most frequent attack class. The true class is the most frequent attack type of all its flagged windows, or normal for a false alarm.

{alarm_table}

## Reliability on `trial`

Flagged windows in groups by their probability of an attack, which is 1 minus the probability of normal. The windows of one attack are not independent, so the groups hold less evidence than their numbers suggest.

{reliability_table}

## Spoofing windows that M3 misses on `trial`

{missed_table}

{missed_note}

## Feature importance on `validation` (permutation macro F1 drop)

{importance_table}

## Five-way stream ablation

Note: `Modbus-only` and `Telemetry-only` use raw stream columns (setpoints or sensors) without the context flags. `Modbus-only` also has `windows_since_change`, because it comes from the setpoints alone. `Fused (no M1/M2)` and `Fused + M2 (published)` use PLC-agnostic inputs. In brackets: macro F1 and log-loss on flagged windows.

{ablation_table}

## Spread over resampled training days

The {n_days} days of `train` are drawn again with replacement, once for each of {n_states} random states. The M2 residuals stay fixed, so this is the spread of M3 only. They are out-of-fold (OOF): those of a day come from an M2 that has not learned from this day. "Attacks named" counts as in [Windows](#windows).

{resample_table}

## Model

- `HistGradientBoostingClassifier` (`max_iter=200`, `learning_rate=0.05`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=0`) with the fourth root of the inverse class frequency as weight, followed by temperature scaling (`T = {temperature}`) on the flagged rows of `train`. Temperature scaling divides the logarithms of the probabilities by one number T: above 1 it makes them less sure, and the most likely class stays the same.
- Features ({n_features}): {feature_list}. The [brief](../../briefs/m3-attack-classifier.md) explains them.
- M2 residual scales come from the 90th percentile of `attack_free(train)` 5-fold GroupKFold OOF residuals, capped at {m2_cap:.1f}. M3 never trains on `sweep` rows directly, though M2 uses `sweep`.
- Scoring the newest 3-PLC window from the rows of the last {needed} windows takes {m3_med:.1f} ms for M3 alone (max {m3_max:.1f} ms) and {all_med:.1f} ms for M1 + M2 + M3 combined (max {all_max:.1f} ms). The plan allows 100 ms.
"""


def f1_difference(a: float, b: float) -> float:
    """a - b of two F1 values as the text prints them. 0 if they are about equal."""
    apart = round(round(a, 3) - round(b, 3), 3)
    return apart if abs(apart) >= F1_APART else 0.0


def render_readme(summary: dict, snapshots: dict[str, Snapshot], has_chart: bool = True) -> str:
    """Format README.md directly from summary so text and JSON cannot drift. Every comparison follows the numbers."""
    results, by_rule, baselines = summary["splits"], summary["rules"], summary["majority_class_macro_f1"]
    tr_res, ablation = results["trial"], summary["ablation"]

    def verdict(split: str) -> tuple[float, float, str]:
        """Macro F1 of M3, that of the better form of the rules, and what this says."""
        m3, better = results[split]["macro_f1"], max(r["macro_f1"] for r in by_rule[split].values())
        apart = f1_difference(m3, better)
        return m3, better, "M3 is better" if apart > 0 else "the rules are better" if apart < 0 else "about equal"

    m3, better, says = verdict("trial")
    answer = (f"On `trial`, M3 reaches a macro F1 of **{m3:.3f}** per window. Simple rules reach **{better:.3f}** in "
              f"the better of two forms: {says}.")
    all_splits = " ".join(
        f"On `{split}`: M3 {m3:.3f}, the rules {better:.3f}, the majority class {baselines[split]:.3f} ({says})."
        for split in MEASURED for m3, better, says in (verdict(split),))

    apart = {cls: f1_difference(tr_res["per_class"][cls]["f1"], max(
        r["per_class"][cls]["f1"] for r in by_rule["trial"].values())) for cls in CLASSES}
    by_class = " ".join(f"{label}: {', '.join(f'`{cls}`' for cls in names) or 'none'}." for label, names in (
        ("M3 is better", [cls for cls in CLASSES if apart[cls] > 0]),
        ("About equal", [cls for cls in CLASSES if apart[cls] == 0]),
        ("The rules are better", [cls for cls in CLASSES if apart[cls] < 0])))
    lowest = min(CLASSES, key=lambda cls: tr_res["per_class"][cls]["f1"])

    real, false = ([a for a in summary["alarms"] if (a["true_class"] == NORMAL) == is_false]
                   for is_false in (False, True))
    named, called = (
        {who: [sum((a["moments"][m][who] == a["true_class"]) == right for a in alarms) for m in MOMENTS]
         for who in ("m3", "rules")} for alarms, right in ((real, True), (false, False)))

    def at_moments(counts: list[int]) -> str:
        return f"{counts[0]} in the first window, {counts[1]} after 2 more windows and {counts[2]} at the end"

    sets_above = " ".join(
        f"On `{split}`: {', '.join(above) or 'none'}." for split in MEASURED for above in ([
            f"`{label}` on {where} ({d[split][key]:.3f}, published {ablation[PUBLISHED][split][key]:.3f})"
            for key, where in (("macro_f1", "all windows"), ("triggered_macro_f1", "flagged windows"))
            for label, d in ablation.items()
            if f1_difference(d[split][key], ablation[PUBLISHED][split][key]) > 0],))
    groups_off = ", ".join(
        f"{g['from']:g} to {g['to']:g} (mean {g['mean_probability']:.3f}, real {g['share_of_attacks']:.3f})"
        for g in summary["reliability"]
        if g["number"] and abs(g["mean_probability"] - g["share_of_attacks"]) > RELIABILITY_OFF) or "none"

    spoofing = tr_res["spoofing_by_plc"]
    spoofing_by_plc = " ".join(
        f"At {plc}, M3 finds {w['recall']:.2f} of the {w['rows']} windows and names {e['correct']} of "
        f"{e['triggered']} flagged attacks in their first flagged window ({e['total']} attacks)."
        for plc, w in spoofing["windows"].items() for e in (spoofing["events"][plc],))

    split_rows, rule_rows = [], []
    for name in MEASURED:
        r, normal = results[name], results[name]["normal_false_positives"]
        split_rows.append([
            f"`{name}`", f"{baselines[name]:.3f}", f"{r['macro_f1']:.3f}",
            f"{r['triggered']['macro_f1']:.3f}", f"{r['triggered']['log_loss']:.3f}",
            f"{r['triggered']['brier']:.3f}",
            f"{r['events']['correct']}/{r['events']['triggered']} ({r['events']['total']} total)",
            f"{normal['total']} ({normal['in_settling']} settling, {normal['in_maintenance']} maintenance)",
        ])
        rule_rows += [[f"`{name}`", label, f"{d['macro_f1']:.3f}",
                       *(f"{d['per_class'][cls]['f1']:.3f}" for cls in CLASSES), d["normal_false_positives"]["total"]]
                      for label, d in (("M3", r), *((RULES[form], d) for form, d in by_rule[name].items()))]

    per_class_rows = [
        [cls, f"{tr_res['per_class'][cls]['precision']:.3f}", f"{tr_res['per_class'][cls]['recall']:.3f}",
         f"{tr_res['per_class'][cls]['f1']:.3f}", tr_res["per_class"][cls]["support"]]
        for cls in CLASSES
    ]
    importance_rows = [
        [f"`{feat}`", f"{0.0 if abs(score) < 5e-5 else score:.4f}"]
        for feat, score in summary["feature_importances"].items()
    ]
    ablation_rows = [
        [label, *(f"{r['macro_f1']:.3f} ({r['triggered_macro_f1']:.3f}/{r['triggered_log_loss']:.3f})"
                  for r in (d[split] for split in MEASURED))]
        for label, d in ablation.items()
    ]
    resample_rows = []
    for r in summary["resamples"]:
        ev = r["trial_spoofing_by_plc"]["events"]
        w = r["trial_spoofing_by_plc"]["windows"]
        e2 = ev.get("PLC-2", {"correct": 0, "triggered": 0})
        e3 = ev.get("PLC-3", {"correct": 0, "triggered": 0})
        resample_rows.append([
            r["random_state"], f"{r['validation_macro_f1']:.3f}", f"{r['trial_macro_f1']:.3f}",
            f"{w.get('PLC-2', {'recall': 0.0})['recall']:.2f} ({e2['correct']}/{e2['triggered']})",
            f"{w.get('PLC-3', {'recall': 0.0})['recall']:.2f} ({e3['correct']}/{e3['triggered']})",
        ])

    missed = dict(sorted(summary["missed_spoofing"].items()))
    spoofed = [a for a in snapshots["trial"].attacks if a.attack_type is AttackType.SENSOR_SPOOFING]
    hold = {plc: max(a.parameters["restored_after_s"] for a in spoofed if a.target_plc == plc) for plc in missed}
    missed_note = [f"At {plc}, every attack put the setpoint back within {ceil(hold[plc] / 60)} minutes, so there is "
                   "no such window (0 of 0)." for plc, parts in missed.items() if not parts["late"]["windows"]]
    if len(missed_note) < len(missed):
        longest = max((a.end_ts - a.start_ts).total_seconds() for a in spoofed)
        missed_note.insert(0, f"These attacks last at most {ceil(longest / 60)} minutes, so the last column covers at "
                              f"most windows {LATE} to {ceil(longest / WINDOW.total_seconds()) - 1} after the change.")

    def share(value: Optional[float]) -> str:
        return "none" if value is None else f"{value:.3f}"

    temp = summary["temperature"]
    temp_str = "none" if temp is None else f"{temp:.3f}"
    latency = summary["scoring_time_ms"]

    return README.format(
        answer=answer, f1_apart=F1_APART, all_splits=all_splits, days=simulated_days(snapshots["trial"]),
        by_class=by_class, lowest=lowest, lowest_f1=tr_res["per_class"][lowest], n_real=len(real), n_false=len(false),
        named_m3=at_moments(named["m3"]), named_rules=at_moments(named["rules"]),
        false_m3=at_moments(called["m3"]), false_rules=at_moments(called["rules"]),
        normal_called="M3 {}, the rules {}, their second form {}.".format(*(
            r["normal_false_positives"]["total"] for r in (tr_res, *(by_rule["trial"][form] for form in RULES)))),
        spoofing_by_plc=spoofing_by_plc, trial_mf1=tr_res["macro_f1"],
        tel_only_trial=ablation["Telemetry-only (raw sensors)"]["trial"]["macro_f1"],
        mod_only_trial=ablation["Modbus-only (+ raw setpoints)"]["trial"]["macro_f1"],
        published=PUBLISHED, sets_above=sets_above, off=RELIABILITY_OFF, groups_off=groups_off,
        mlflow_run=summary["mlflow_run_id"], experiment=summary["experiment"],
        sources=source_lines(snapshots),
        split_table=table(
            ["Split", "Majority class", "Macro F1 of M3", "Flagged: macro F1", "Flagged: log-loss", "Flagged: Brier",
             "Named at first", "Normal windows called an attack"], split_rows),
        rules_table=table(["Split", "", "Macro F1", *CLASSES, "Normal windows called an attack"], rule_rows),
        hold=summary["recent_change_windows"],
        per_class_table=table(["Class", "Precision", "Recall", "F1", "Support"], per_class_rows),
        confusion_table=table(["", *CLASSES], [[c, *row] for c, row in zip(CLASSES, tr_res["confusion_matrix"])]),
        chart_block=f"\n\n![M3 confusion matrix on trial]({CHART})" if has_chart else "",
        alarm_table=table(["", *(m.replace("_", " ").capitalize() for m in MOMENTS)], [
            [f"{label}: {what} ({total})", *counts[who]]
            for what, total, counts in (("attack alarms with the right class", len(real), named),
                                        ("false alarms called an attack", len(false), called))
            for who, label in (("m3", "M3"), ("rules", "Rules, second form"))]),
        reliability_table=table(["Probability of an attack", "Windows", "Mean probability", "Real share of attacks"], [
            [f"{g['from']:g} to {g['to']:g}", g["number"], share(g["mean_probability"]), share(g["share_of_attacks"])]
            for g in summary["reliability"]]),
        missed_table=table(
            ["PLC", "All windows", f"{LATE} windows or more after the setpoint change, before it is put back"],
            [[plc, *(f"{n['missed']} of {n['windows']}" for n in parts.values())]
             for plc, parts in missed.items()]),
        missed_note=" ".join(missed_note),
        importance_table=table(["Feature", "Mean macro F1 drop"], importance_rows),
        ablation_table=table(["Feature set", *(f"`{split}`" for split in MEASURED)], ablation_rows),
        n_days=len(summary["snapshots"]["train"]["seeds"]), n_states=len(summary["resamples"]),
        resample_table=table(
            ["Random state", "Macro F1 on `validation`", "Macro F1 on `trial`",
             *(f"Spoofing at {plc} on `trial`: recall (attacks named)" for plc in ("PLC-2", "PLC-3"))], resample_rows),
        temperature=temp_str, n_features=len(FEATURES),
        feature_list=", ".join(f"`{f}`" for f in FEATURES), m2_cap=M2_CAP, needed=NEEDED,
        m3_med=latency["m3_only"]["median"], m3_max=latency["m3_only"]["max"],
        all_med=latency["m1_m2_m3"]["median"], all_max=latency["m1_m2_m3"]["max"],
    )


def train(snapshots_dir: Path = SNAPSHOTS, out: Path = OUT) -> dict:
    import mlflow

    snapshots = load_snapshots(snapshots_dir, SPLITS)

    with mlflow.start_run() as run:
        oof_m1, oof_m2, m2_scales = oof_signals(snapshots["train"], snapshots["sweep"])
        m1_art = m1_train.fit(snapshots["train"])
        m2_art = m2_train.fit({"train": snapshots["train"], "sweep": snapshots["sweep"]})

        val_m1 = m1_score(m1_art, snapshots["validation"].table)
        m1_thr = m1_train.find_threshold(snapshots["validation"], val_m1, m1_train.LIMIT)
        val_m2 = m2_score(m2_art, snapshots["validation"].table)
        m2_thrs = m2_train.find_thresholds(snapshots["validation"], val_m2, (m2_train.LIMIT,))[m2_train.LIMIT]

        train_trig = train_trigger_mask(snapshots["train"], oof_m1, oof_m2, m2_scales)
        fitted = fit(snapshots["train"], oof_m2, m2_scales, FEATURES, trigger_flags=train_trig)

        split_signals, by_rule = {}, {}
        for name in MEASURED:
            s1 = m1_score(m1_art, snapshots[name].table)
            s2 = m2_score(m2_art, snapshots[name].table)
            split_signals[name] = (s1, s2, trigger_mask(snapshots[name], s1, m1_thr, s2, m2_thrs))
            m2_alarm = m2_flag(s2, m2_thrs)
            recent = changed_recently(snapshots["train"], snapshots[name])
            by_rule[name] = {"rules": rules(snapshots["train"], snapshots[name], m2_alarm),
                             "rules_recent_change": rules(snapshots["train"], snapshots[name], m2_alarm & recent)}

        fitted["feature_importances"] = compute_importances(fitted, snapshots["validation"], split_signals["validation"][1])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_path = tmp_dir / "m3.joblib"
            joblib.dump(fitted, model_path, compress=3)
            artifact = load(model_path)  # measure the reloaded file, not the in-memory object

            results = {
                name: evaluate_split(artifact, snapshots[name], split_signals[name][1], split_signals[name][2])
                for name in MEASURED
            }
            baselines = {name: majority_class(snapshots["train"], snapshots[name])["macro_f1"] for name in MEASURED}
            rule_results = {name: {form: evaluate_rules(snapshots[name], predicted, split_signals[name][2])
                                   for form, predicted in by_rule[name].items()} for name in MEASURED}
            trial, trial_trig = snapshots["trial"], split_signals["trial"][2]
            trial_probs = predict_proba(artifact, trial.table, m2_scores=split_signals["trial"][1])

            ablation_results = {}
            for label, feats in ABLATIONS:
                if label == PUBLISHED:
                    ablation_results[label] = results
                    continue
                use_m2 = "m2_alarm_norm" in feats
                ab_art = fit(snapshots["train"], oof_m2 if use_m2 else None, m2_scales if use_m2 else None,
                             feats, trigger_flags=train_trig)
                ablation_results[label] = {
                    name: evaluate_split(ab_art, snapshots[name], split_signals[name][1] if use_m2 else None,
                                         split_signals[name][2])
                    for name in MEASURED
                }
            ablation_results["Fused + M1 + M2"] = _ablation_with_m1(
                snapshots["train"], oof_m1, oof_m2, m2_scales, train_trig, snapshots, split_signals,
            )

            resample_results = []
            # ponytail: reuses fixed oof_m2 residuals across resamples instead of refitting M2 25 times;
            # measures M3 training-day spread only, not M2 spread.
            for state in RESAMPLES:
                r_art = fit(snapshots["train"], oof_m2, m2_scales, FEATURES, trigger_flags=train_trig, resample=state)
                resample_results.append({
                    "random_state": state,
                    **{name: evaluate_split(r_art, snapshots[name], split_signals[name][1], split_signals[name][2])
                       for name in ("validation", "trial")},
                })

            latency = scoring_time_ms(artifact, m1_art, m2_art, snapshots["validation"])
            snap_sources = sources(snapshots)
            tr_res = results["trial"]

            summary = {
                "mlflow_run_id": run.info.run_id,
                "experiment": EXPERIMENT,
                "snapshots": snap_sources,
                "parameters": {**PARAMETERS, "m2_cap": M2_CAP, "oof_folds": OOF_FOLDS},
                "temperature": artifact["temperature"],
                "features": list(FEATURES),
                "feature_importances": artifact["feature_importances"],
                "m2_scales": {s: m2_scales[s] for s in ALARM_SENSORS},
                "majority_class_macro_f1": baselines,
                "splits": results,
                "rules": rule_results,
                "recent_change_windows": longest_hold(snapshots["train"]),
                "alarms": per_alarm(trial, trial_trig, trial_probs, by_rule["trial"]["rules_recent_change"]),
                "reliability": reliability(1 - trial_probs[trial_trig, 0],
                                           trial.column("label")[trial_trig] != NORMAL, RELIABILITY_BORDERS),
                "missed_spoofing": missed_spoofing(trial, np.array(CLASSES)[trial_probs.argmax(axis=1)]),
                "ablation": {
                    label: {
                        sp: {
                            "macro_f1": d["macro_f1"],
                            "triggered_macro_f1": d["triggered"]["macro_f1"],
                            "triggered_log_loss": d["triggered"]["log_loss"],
                            "triggered_brier": d["triggered"]["brier"],
                            "events": d["events"],
                        }
                        for sp, d in sp_dict.items()
                    }
                    for label, sp_dict in ablation_results.items()
                },
                "resamples": [
                    {
                        "random_state": r["random_state"],
                        "validation_macro_f1": r["validation"]["macro_f1"],
                        "trial_macro_f1": r["trial"]["macro_f1"],
                        "trial_spoofing_by_plc": r["trial"]["spoofing_by_plc"],
                    }
                    for r in resample_results
                ],
                "scoring_time_ms": latency,
                "feature_version": FEATURE_VERSION,
                "training_rows": artifact["training_rows"],
                "sklearn_version": sklearn.__version__,
            }

            res_dir = tmp_dir / "results"
            has_chart = draw_confusion(tr_res["confusion_matrix"], res_dir / CHART)
            text = render_readme(summary, snapshots, has_chart=has_chart)
            write_results(res_dir, summary, text)
            publish(
                model_path, res_dir, out, CHART,
                {
                    **PARAMETERS,
                    "m2_cap": M2_CAP,
                    "oof_folds": OOF_FOLDS,
                    "temperature": str(artifact["temperature"]),
                    "feature_version": FEATURE_VERSION,
                    "training_rows": artifact["training_rows"],
                    "sklearn_version": sklearn.__version__,
                    "m2_scales": ",".join(f"{s}={m2_scales[s]:.6f}" for s in ALARM_SENSORS),
                    "features": ",".join(FEATURES),
                },
                {
                    "validation_macro_f1": results["validation"]["macro_f1"],
                    "validation_known_source_macro_f1": results["validation_known_source"]["macro_f1"],
                    "trial_macro_f1": tr_res["macro_f1"],
                    "trial_triggered_macro_f1": tr_res["triggered"]["macro_f1"],
                    "trial_triggered_log_loss": tr_res["triggered"]["log_loss"],
                    "scoring_m3_median_ms": latency["m3_only"]["median"],
                    "scoring_all_median_ms": latency["m1_m2_m3"]["median"],
                },
                snap_sources,
            )
    return summary


def main(argv=None) -> None:
    summary = run_training(argv, "python -m training.m3", __doc__.splitlines()[0], EXPERIMENT,
                           lambda: train(SNAPSHOTS, OUT))
    for name in MEASURED:
        r, better = summary["splits"][name], max(form["macro_f1"] for form in summary["rules"][name].values())
        print(f"{name}: macro F1 {r['macro_f1']:.3f}, rules {better:.3f} in their better form (triggered {r['triggered']['macro_f1']:.3f}, "
              f"log-loss {r['triggered']['log_loss']:.3f}, events {r['events']['correct']}/{r['events']['triggered']})")
    print(f"wrote {OUT / 'README.md'} and {OUT / 'summary.json'} (MLflow run {summary['mlflow_run_id']})")


if __name__ == "__main__":
    main()
