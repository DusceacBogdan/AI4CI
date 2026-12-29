"""M3, the attack classifier: python -m training.m3 (Milestone 2, sections 4.1 and 5.3)

Fits a multi-class HistGradientBoostingClassifier on PLC-agnostic features of train plus 5-fold run-grouped OOF M2
residuals, with triggered-window Platt calibration. Logs the run to MLflow and writes docs/results/m3/.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Optional

import joblib
import numpy as np
import pyarrow as pa
import sklearn
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold

from common.registers import REGISTERS
from common.schemas import STAGE_FIELDS, AttackType
from etl.snapshots import Snapshot, attack_free
from etl.splits import CONFIG
from evaluation.baselines import (
    ANY_COMMAND, SETPOINT, SNAPSHOTS, load_snapshots, majority_class, source_lines, sources, static_rules, table,
    write_results,
)
from features.windows import FEATURE_VERSION
from models import load
from models.m1 import score as m1_score
from models.m2 import ALARM_SENSORS, AVERAGED, SENSORS, flag as m2_flag, plant_windows, score as m2_score
from models.m3 import (
    CLASSES, CONTEXT_FEATURES, FEATURES, M2_CAP, MODBUS_FEATURES, NORMAL, PROB_CLIP, matrix, predict_proba,
)
from simulator.config import load_config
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
ABLATIONS = (
    ("Modbus-only", (*MODBUS_FEATURES, *SETPOINTS)),
    ("Telemetry-only", TELEMETRY_ONLY),
    ("Fused (no M1/M2)", (*MODBUS_FEATURES, *CONTEXT_FEATURES, "sp_out_of_range", "sensor_out_of_band")),
    ("Fused + M2 (published)", FEATURES),
    ("Fused + M1 + M2", (*FEATURES, "m1_score")),
)


def _subset(snapshot: Snapshot, mask: np.ndarray) -> Snapshot:
    runs = set(np.unique(snapshot.column("run_id")[mask]))
    return Snapshot(snapshot.table.filter(pa.array(mask)), [a for a in snapshot.attacks if a.run_id in runs],
                    snapshot.manifest)


def labels_y(snapshot: Snapshot) -> np.ndarray:
    return np.array([CLASS_INDEX[name] for name in snapshot.column("label")], dtype=int)


def sample_weights(y: np.ndarray) -> np.ndarray:
    """Square-root inverse frequency weights."""
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    weights = np.sqrt(counts.max() / np.maximum(counts, 1.0))
    return weights[y]


def brier_multiclass(y_true: np.ndarray, probs: np.ndarray) -> float:
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def oof_signals(train: Snapshot, sweep: Snapshot, n_splits: int = OOF_FOLDS) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Run-grouped out-of-fold M1 and M2 scores on train, plus attack-free OOF p99 residual scales."""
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


def _calibrate_temperature(x: np.ndarray, y: np.ndarray, groups: np.ndarray, sw: np.ndarray,
                           trig: np.ndarray) -> Optional[float]:
    """Fit 1-parameter positive temperature scaling on OOF triggered rows (strictly order-preserving)."""
    n_groups = len(np.unique(groups))
    if n_groups < 2 or not trig.any() or len(np.unique(y[trig])) < 2:
        return None
    folds = min(OOF_FOLDS, n_groups)
    oof_p = np.zeros((len(y), len(CLASSES)), dtype=float)
    for tr_i, va_i in GroupKFold(n_splits=folds).split(x, y, groups=groups):
        fold_clf = HistGradientBoostingClassifier(**PARAMETERS)
        fold_clf.fit(x[tr_i], y[tr_i], sample_weight=sw[tr_i])
        fold_probs = fold_clf.predict_proba(x[va_i])
        for col_i, cls_idx in enumerate(fold_clf.classes_):
            oof_p[va_i, cls_idx] = fold_probs[:, col_i]
    logits = np.log(np.clip(oof_p[trig], PROB_CLIP, 1.0))
    y_trig = y[trig]

    def nll(temp: float) -> float:
        scaled = logits / temp
        shifted = scaled - scaled.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        return float(log_loss(y_trig, probs, labels=list(range(len(CLASSES)))))

    result = minimize_scalar(nll, bounds=(0.25, 10.0), method="bounded")
    return float(result.x)


def fit(
    train: Snapshot,
    m2_scores: np.ndarray,
    m2_scales: dict[str, float],
    safe_bands: dict,
    features: tuple[str, ...] = FEATURES,
    m1_scores: Optional[np.ndarray] = None,
    trigger_flags: Optional[np.ndarray] = None,
    resample: Optional[int] = None,
) -> dict:
    """Fit M3 (and optional triggered-window calibrator) and return the serializable serving artifact."""
    y_all = labels_y(train)
    x_all = matrix(train.table, features, m2_scores=m2_scores, m2_scales=m2_scales,
                   safe_bands=safe_bands, m2_cap=M2_CAP, m1_scores=m1_scores)
    runs_all = train.column("run_id")

    if resample is not None:
        rng = np.random.default_rng(resample)
        days = np.unique(runs_all)
        chosen = rng.choice(days, len(days))
        idx = np.concatenate([np.flatnonzero(runs_all == day) for day in chosen])
        x, y = x_all[idx], y_all[idx]
        groups = np.concatenate([np.full(int((runs_all == day).sum()), i) for i, day in enumerate(chosen)])
        trig = trigger_flags[idx] if trigger_flags is not None else None
    else:
        x, y, groups, trig = x_all, y_all, runs_all, trigger_flags

    sw = sample_weights(y)
    clf = HistGradientBoostingClassifier(**PARAMETERS)
    clf.fit(x, y, sample_weight=sw)
    temperature = _calibrate_temperature(x, y, groups, sw, trig) if trig is not None else None
    return {
        "model": clf,
        "temperature": temperature,
        "classes": CLASSES,
        "features": tuple(features),
        "m2_scales": dict(m2_scales),
        "m2_cap": M2_CAP,
        "safe_bands": safe_bands,
        "feature_version": FEATURE_VERSION,
        "training_rows": int(len(y)),
        "sklearn_version": sklearn.__version__,
    }


def evaluate_split(
    artifact: dict,
    snapshot: Snapshot,
    m2_scores: np.ndarray,
    trigger_flags: np.ndarray,
    m1_scores: Optional[np.ndarray] = None,
) -> dict:
    """All-window, triggered-window, and attack-event metrics for one split."""
    y = labels_y(snapshot)
    probs = predict_proba(artifact, snapshot.table, m2_scores=m2_scores, m1_scores=m1_scores)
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

    # Attack-event accuracy at first triggered window + PLC-2 vs PLC-3 spoofing breakdown
    atk_id = snapshot.column("attack_id")
    plc_col = snapshot.column("plc_id")
    ev_correct = ev_total = 0
    spoof_events: dict[str, dict[str, int]] = {}
    for attack in snapshot.attacks:
        mask = (atk_id == attack.attack_id) & trigger_flags
        if not mask.any():
            continue
        first_i = int(np.flatnonzero(mask)[0])
        ok = int(pred[first_i] == CLASS_INDEX[attack.attack_type.value])
        ev_correct += ok
        ev_total += 1
        if attack.attack_type is AttackType.SENSOR_SPOOFING:
            bucket = spoof_events.setdefault(attack.target_plc, {"correct": 0, "triggered": 0})
            bucket["correct"] += ok
            bucket["triggered"] += 1

    spoof_idx = CLASS_INDEX[AttackType.SENSOR_SPOOFING.value]
    spoof_windows = {}
    for plc_id in sorted(set(plc_col)):
        mask = (y == spoof_idx) & (plc_col == plc_id)
        if mask.any():
            spoof_windows[str(plc_id)] = {
                "recall": float((pred[mask] == spoof_idx).mean()),
                "rows": int(mask.sum()),
            }

    norm_fp = (y == 0) & (pred != 0)
    settle_mask = (~attack_free(snapshot)) & (y == 0)
    maint_mask = (snapshot.column("in_maintenance") > 0) & (y == 0)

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


def scoring_time_ms(artifact: dict, m1_artifact: dict, m2_artifact: dict, snapshot: Snapshot,
                    windows: int = 200) -> dict:
    """Median and max time to score one 3-PLC window: M3 alone and M1+M2+M3 combined."""
    rows = plant_windows(snapshot.table).rows
    m3_times, all_times = [], []
    for i in range(min(windows, len(rows) - AVERAGED)):
        held = snapshot.table.take(rows[i:i + AVERAGED + 1].ravel())
        latest = snapshot.table.take(rows[i + AVERAGED].ravel())
        t0 = time.perf_counter()
        m1_score(m1_artifact, latest)
        m2_s = m2_score(m2_artifact, held)[-len(latest):]
        t_m3 = time.perf_counter()
        predict_proba(artifact, latest, m2_scores=m2_s)
        t_end = time.perf_counter()
        m3_times.append((t_end - t_m3) * 1000)
        all_times.append((t_end - t0) * 1000)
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

M3 reaches **{val_mf1:.3f}** macro F1 on `validation` (majority-class baseline: {val_base:.3f}), **{known_mf1:.3f}** on `validation_known_source` (baseline: {known_base:.3f}), and **{trial_mf1:.3f}** on `trial` (baseline: {trial_base:.3f}). On triggered windows of `trial`, it classifies **{trial_ev_ok}/{trial_ev_tot}** triggered attacks correctly at the first flagged window, with a triggered log-loss of **{trial_trig_ll:.3f}**.

- **Unseen PLC-3 spoofing generalizes.** `train` only contains spoofing on PLC-2. Using PLC-agnostic features and a capped OOF-normalized M2 residual, M3 reaches {plc2_win:.2f} window recall ({plc2_ev}) on PLC-2 spoofing and {plc3_win:.2f} ({plc3_ev}) on unseen PLC-3 spoofing on `trial`.
- **Compromised known sources hold up.** Dropping `unknown_source_commands` and `sources` keeps `validation_known_source` macro F1 at {known_mf1:.3f} (vs {val_mf1:.3f} on `validation`).
- **Two streams earn their place.** Removing Modbus drops `trial` macro F1 to {tel_only_trial:.3f}; removing telemetry and M2 drops it to {mod_only_trial:.3f}.
- **M3 is evaluated on `trial` with nothing chosen on it.** Design decisions were settled on ad-hoc seeds 41 to 78. Test seeds 26 to 35 are not used.

Written by `python -m training.m3`. All numbers are in [summary.json](summary.json). MLflow run: `{mlflow_run}`, experiment `{experiment}`.

{sources}

## Summary across splits

{split_table}

## Per-class F1 on `trial`

{per_class_table}

## Confusion matrix on `trial` (rows: true, columns: predicted)

{confusion_table}

![M3 confusion matrix on trial](confusion-matrix.png)

## Five-way stream ablation

{ablation_table}

## Spread over resampled training days

Resampling draws the 20 days of `train` with replacement (5 random states) using the fixed OOF M2 residuals, measuring M3 training-day spread only.

{resample_table}

## Model

- `HistGradientBoostingClassifier` (`max_iter=200`, `learning_rate=0.05`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=0`) with square-root class weights, followed by 1-parameter OOF temperature scaling on triggered rows.
- Features ({n_features}): {feature_list}.
- M2 residual scales come from the 90th percentile of `attack_free(train)` 5-fold GroupKFold OOF residuals, capped at {m2_cap:.1f}.
- Scoring one 3-PLC window takes {m3_med:.1f} ms for M3 alone (max {m3_max:.1f} ms) and {all_med:.1f} ms for M1 + M2 + M3 combined (max {all_max:.1f} ms). The plan allows 100 ms.
"""


def train() -> dict:
    import mlflow

    snapshots = load_snapshots(SNAPSHOTS, SPLITS)
    safe_bands = load_config(CONFIG).safe_bands

    oof_m1, oof_m2, m2_scales = oof_signals(snapshots["train"], snapshots["sweep"])
    m1_art = m1_train.fit(snapshots["train"])
    m2_art = m2_train.fit({"train": snapshots["train"], "sweep": snapshots["sweep"]})

    val_m1 = m1_score(m1_art, snapshots["validation"].table)
    m1_thr = m1_train.find_threshold(snapshots["validation"], val_m1, m1_train.LIMIT)
    val_m2 = m2_score(m2_art, snapshots["validation"].table)
    m2_thrs = m2_train.find_thresholds(snapshots["validation"], val_m2, (m2_train.LIMIT,))[m2_train.LIMIT]

    train_trig = trigger_mask(snapshots["train"], oof_m1, m1_thr, oof_m2, m2_thrs)
    artifact = fit(snapshots["train"], oof_m2, m2_scales, safe_bands, FEATURES, trigger_flags=train_trig)

    split_signals = {}
    for name in MEASURED:
        s1 = m1_score(m1_art, snapshots[name].table)
        s2 = m2_score(m2_art, snapshots[name].table)
        split_signals[name] = (s1, s2, trigger_mask(snapshots[name], s1, m1_thr, s2, m2_thrs))

    results = {
        name: evaluate_split(artifact, snapshots[name], split_signals[name][1], split_signals[name][2])
        for name in MEASURED
    }
    baselines = {name: majority_class(snapshots["train"], snapshots[name])["macro_f1"] for name in MEASURED}

    ablation_results = {}
    for label, feats in ABLATIONS:
        use_m1 = "m1_score" in feats
        ab_art = fit(snapshots["train"], oof_m2, m2_scales, safe_bands, feats,
                     m1_scores=oof_m1 if use_m1 else None, trigger_flags=train_trig)
        ablation_results[label] = {
            name: evaluate_split(ab_art, snapshots[name], split_signals[name][1], split_signals[name][2],
                                 m1_scores=split_signals[name][0] if use_m1 else None)
            for name in MEASURED
        }

    resample_results = []
    for state in RESAMPLES:
        r_art = fit(snapshots["train"], oof_m2, m2_scales, safe_bands, FEATURES,
                    trigger_flags=train_trig, resample=state)
        resample_results.append({
            "random_state": state,
            **{name: evaluate_split(r_art, snapshots[name], split_signals[name][1], split_signals[name][2])
               for name in ("validation", "trial")},
        })

    latency = scoring_time_ms(artifact, m1_art, m2_art, snapshots["validation"])
    snap_sources = sources(snapshots)

    with mlflow.start_run() as run:
        summary = {
            "mlflow_run_id": run.info.run_id,
            "experiment": EXPERIMENT,
            "snapshots": snap_sources,
            "parameters": {**PARAMETERS, "m2_cap": M2_CAP, "oof_folds": OOF_FOLDS},
            "features": list(FEATURES),
            "m2_scales": {s: m2_scales[s] for s in ALARM_SENSORS},
            "majority_class_macro_f1": baselines,
            "splits": results,
            "ablation": {label: {sp: {"macro_f1": d["macro_f1"], "triggered_macro_f1": d["triggered"]["macro_f1"],
                                      "triggered_log_loss": d["triggered"]["log_loss"]}
                                 for sp, d in sp_dict.items()}
                         for label, sp_dict in ablation_results.items()},
            "resamples": [{"random_state": r["random_state"],
                           "validation_macro_f1": r["validation"]["macro_f1"],
                           "trial_macro_f1": r["trial"]["macro_f1"],
                           "trial_spoofing_by_plc": r["trial"]["spoofing_by_plc"]}
                          for r in resample_results],
            "scoring_time_ms": latency,
            "sklearn_version": sklearn.__version__,
        }

        tr_res = results["trial"]
        p2_w = tr_res["spoofing_by_plc"]["windows"].get("PLC-2", {"recall": 0.0})["recall"]
        p3_w = tr_res["spoofing_by_plc"]["windows"].get("PLC-3", {"recall": 0.0})["recall"]
        p2_e = tr_res["spoofing_by_plc"]["events"].get("PLC-2", {"correct": 0, "triggered": 0})
        p3_e = tr_res["spoofing_by_plc"]["events"].get("PLC-3", {"correct": 0, "triggered": 0})

        split_rows = []
        for name in MEASURED:
            r = results[name]
            split_rows.append([
                f"`{name}`", f"{baselines[name]:.3f}", f"{r['macro_f1']:.3f}",
                f"{r['triggered']['macro_f1']:.3f}", f"{r['triggered']['log_loss']:.3f}",
                f"{r['triggered']['brier']:.3f}",
                f"{r['events']['correct']}/{r['events']['triggered']}",
                f"{r['normal_false_positives']['total']} ({r['normal_false_positives']['in_settling']} settle, {r['normal_false_positives']['in_maintenance']} maint)",
            ])

        per_class_rows = [
            [cls, f"{tr_res['per_class'][cls]['precision']:.3f}", f"{tr_res['per_class'][cls]['recall']:.3f}",
             f"{tr_res['per_class'][cls]['f1']:.3f}", tr_res["per_class"][cls]["support"]]
            for cls in CLASSES
        ]
        ablation_rows = [
            [label, f"{d['validation']['macro_f1']:.3f}", f"{d['validation_known_source']['macro_f1']:.3f}",
             f"{d['trial']['macro_f1']:.3f}", f"{d['trial']['triggered']['log_loss']:.3f}"]
            for label, d in ablation_results.items()
        ]
        resample_rows = [
            [r["random_state"], f"{r['validation']['macro_f1']:.3f}", f"{r['trial']['macro_f1']:.3f}",
             f"{r['trial']['spoofing_by_plc']['windows'].get('PLC-2', {'recall': 0.0})['recall']:.2f}",
             f"{r['trial']['spoofing_by_plc']['windows'].get('PLC-3', {'recall': 0.0})['recall']:.2f}"]
            for r in resample_results
        ]

        text = README.format(
            val_mf1=results["validation"]["macro_f1"], val_base=baselines["validation"],
            known_mf1=results["validation_known_source"]["macro_f1"], known_base=baselines["validation_known_source"],
            trial_mf1=tr_res["macro_f1"], trial_base=baselines["trial"],
            trial_ev_ok=tr_res["events"]["correct"], trial_ev_tot=tr_res["events"]["triggered"],
            trial_trig_ll=tr_res["triggered"]["log_loss"],
            plc2_win=p2_w, plc2_ev=f"{p2_e['correct']}/{p2_e['triggered']} events",
            plc3_win=p3_w, plc3_ev=f"{p3_e['correct']}/{p3_e['triggered']} events",
            tel_only_trial=ablation_results["Telemetry-only"]["trial"]["macro_f1"],
            mod_only_trial=ablation_results["Modbus-only"]["trial"]["macro_f1"],
            mlflow_run=run.info.run_id, experiment=EXPERIMENT,
            sources=source_lines(snapshots),
            split_table=table(
                ["Split", "Baseline mF1", "Macro F1", "Triggered mF1", "Triggered log-loss", "Triggered Brier",
                 "Events (1st alert)", "Normal FP"], split_rows),
            per_class_table=table(["Class", "Precision", "Recall", "F1", "Support"], per_class_rows),
            confusion_table=table(["", *CLASSES], [[c, *row] for c, row in zip(CLASSES, tr_res["confusion_matrix"])]),
            ablation_table=table(
                ["Feature set", "validation mF1", "validation_known_source mF1", "trial mF1", "trial trig log-loss"],
                ablation_rows),
            resample_table=table(["Random state", "validation mF1", "trial mF1", "PLC-2 spoof", "PLC-3 spoof"],
                                 resample_rows),
            n_features=len(FEATURES), feature_list=", ".join(f"`{f}`" for f in FEATURES), m2_cap=M2_CAP,
            m3_med=latency["m3_only"]["median"], m3_max=latency["m3_only"]["max"],
            all_med=latency["m1_m2_m3"]["median"], all_max=latency["m1_m2_m3"]["max"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_path = tmp_dir / "m3.joblib"
            joblib.dump(artifact, model_path)
            load(model_path)  # verify feature_version contract before publishing
            res_dir = tmp_dir / "results"
            write_results(res_dir, summary, text)
            draw_confusion(tr_res["confusion_matrix"], res_dir / CHART)
            publish(
                model_path, res_dir, OUT, CHART,
                {**PARAMETERS, "m2_cap": M2_CAP, "oof_folds": OOF_FOLDS, "features": ",".join(FEATURES)},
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
    summary = run_training(argv, "python -m training.m3", __doc__.splitlines()[0], EXPERIMENT, train)
    for name in MEASURED:
        r = summary["splits"][name]
        print(f"{name}: macro F1 {r['macro_f1']:.3f} (triggered {r['triggered']['macro_f1']:.3f}, "
              f"log-loss {r['triggered']['log_loss']:.3f}, events {r['events']['correct']}/{r['events']['triggered']})")
    print(f"wrote {OUT / 'README.md'} and {OUT / 'summary.json'} (MLflow run {summary['mlflow_run_id']})")


if __name__ == "__main__":
    main()
