"""Model evaluation: accuracy, precision, recall, F1, confusion matrix, ROC.

FAKE is treated as the *positive* class, so "precision" answers
"when the model says FAKE, how often is it right?" and "recall" answers
"what share of the truly fake articles did the model catch?".
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .settings import LABELS, METRICS_PARTS_DIR, METRICS_PATH, MODEL_KEYS, MODEL_NAMES


def evaluate_binary(y_true, prob_fake, threshold: float = 0.5) -> dict:
    """Compute every metric shown on the Model Performance page."""
    y_true = np.asarray(y_true).astype(int)
    prob_fake = np.asarray(prob_fake, dtype=float)
    y_pred = (prob_fake >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=[LABELS[0], LABELS[1]], output_dict=True, zero_division=0
    )
    fpr, tpr, _ = roc_curve(y_true, prob_fake)
    # Keep the stored ROC curve small: ~60 evenly spaced points.
    keep = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob_fake)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "per_class": {
            name: {k: float(v) for k, v in report[name].items()} for name in (LABELS[0], LABELS[1])
        },
        "roc_curve": {"fpr": [round(float(x), 5) for x in fpr[keep]], "tpr": [round(float(x), 5) for x in tpr[keep]]},
        "n_test": int(len(y_true)),
    }


def save_metrics_part(name: str, payload: dict) -> Path:
    """Persist one model's (or experiment's) metrics; ``aggregate_metrics`` merges them."""
    METRICS_PARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_PARTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _read_part(name: str):
    path = METRICS_PARTS_DIR / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def aggregate_metrics() -> dict:
    """Merge all saved parts into ``models/metrics.json`` (read by the web app)."""
    models = {}
    for key in MODEL_KEYS:
        part = _read_part(key)
        if part:
            part["display_name"] = MODEL_NAMES[key]
            models[key] = part
    shift = {k: v for k in MODEL_KEYS if (v := _read_part(f"shift_{k}"))}
    dataset = _read_part("dataset") or {}

    best = None
    if models:
        best = max(models, key=lambda k: (models[k]["test"]["f1"], models[k]["test"]["accuracy"]))

    merged = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": dataset,
        "best_model": best,
        "models": models,
        "subject_shift": shift,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def load_metrics() -> dict | None:
    """Return the saved metrics, or ``None`` if the models have not been trained yet."""
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
