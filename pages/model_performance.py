"""Model performance: real metrics read from models/metrics.json (written by the training script)."""
from flask import Blueprint, render_template

from authentication.utils import login_required
from src.prediction import get_predictor
from src.settings import MODEL_KEYS, MODEL_NAMES

bp = Blueprint("model_performance", __name__)


@bp.route("/model-performance")
@login_required
def index():
    predictor = get_predictor()
    metrics = predictor.metrics()
    chart_data = None
    ordered = []
    if metrics and metrics.get("models"):
        ordered = [k for k in MODEL_KEYS if k in metrics["models"]]
        models = metrics["models"]
        chart_data = {
            "names": [MODEL_NAMES[k] for k in ordered],
            "metrics": {
                m: [round(models[k]["test"][m] * 100, 2) for k in ordered]
                for m in ("accuracy", "precision", "recall", "f1")
            },
            "roc": [
                {"name": MODEL_NAMES[k], "fpr": models[k]["test"]["roc_curve"]["fpr"], "tpr": models[k]["test"]["roc_curve"]["tpr"]}
                for k in ordered
            ],
            "lstm_history": models.get("lstm", {}).get("history", []),
            "shift": {
                k: round(v["test"]["accuracy"] * 100, 2) for k, v in (metrics.get("subject_shift") or {}).items()
            },
            "in_dist": {k: round(models[k]["test"]["accuracy"] * 100, 2) for k in ordered},
        }
    return render_template(
        "app/performance.html",
        metrics=metrics,
        ordered=ordered,
        model_names=MODEL_NAMES,
        availability=predictor.available_models(),
        chart_data=chart_data,
    )
