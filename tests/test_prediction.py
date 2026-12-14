"""Tests for the ML pipeline. They use the real trained models in models/ (no mocks)."""
import json
from pathlib import Path

import pytest

from src.evaluation import load_metrics
from src.prediction import get_predictor
from src.preprocessing import clean_text, remove_source_artifacts, tokenize

SAMPLES = json.loads((Path(__file__).parent / "data" / "sample_articles.json").read_text(encoding="utf-8"))
predictor = get_predictor()
needs_models = pytest.mark.skipif(
    predictor.best_model_key() is None, reason="Models not trained yet: python -m src.model_training --models lr rf"
)


# ----------------------------- preprocessing ------------------------------ #
def test_reuters_dateline_is_removed():
    out = clean_text("WASHINGTON (Reuters) - The Senate voted on Tuesday.")
    assert "reuters" not in out and "washington" not in out and "senate voted" in out


def test_cleaning_removes_urls_html_and_stopwords():
    out = clean_text("Visit <b>https://example.com/x</b> and THE president said it!!")
    assert "http" not in out and "<b>" not in out and "the" not in out.split()
    assert "president" in out


def test_tokenize_keeps_stopwords_for_lstm():
    assert tokenize("The cat sat") == ["the", "cat", "sat"]


def test_clean_text_handles_empty_input():
    assert clean_text("") == "" and clean_text(None) == ""


# ------------------------------ prediction -------------------------------- #
@needs_models
def test_prediction_structure_and_ranges():
    s = SAMPLES[0]
    out = predictor.predict(s["title"], s["text"], "auto", 0.8)
    assert out["label"] in {"REAL", "FAKE", "NEEDS_VERIFICATION"}
    assert out["model_label"] in {"REAL", "FAKE"}
    assert 50 <= out["confidence"] <= 100
    assert abs(out["prob_real"] + out["prob_fake"] - 100) < 0.05
    assert out["explanation"]["summary"] and out["explanation"]["disclaimer"]


@needs_models
@pytest.mark.parametrize("model_key", ["logistic_regression", "random_forest"])
def test_classic_models_classify_held_out_articles(model_key):
    correct = 0
    for s in SAMPLES:
        out = predictor.predict(s["title"], s["text"], model_key, 0.5)
        correct += out["model_label"] == s["label"]
    assert correct / len(SAMPLES) >= 0.85, f"{model_key}: {correct}/{len(SAMPLES)}"


@needs_models
def test_lstm_classifies_held_out_articles_if_available():
    info = {m["key"]: m for m in predictor.available_models()}
    if not info["lstm"]["available"]:
        pytest.skip("LSTM not available (TensorFlow not installed or not trained)")
    correct = sum(predictor.predict(s["title"], s["text"], "lstm", 0.5)["model_label"] == s["label"] for s in SAMPLES)
    assert correct / len(SAMPLES) >= 0.85


@needs_models
def test_predictions_are_not_hardcoded():
    """Different inputs must produce different scores, and both classes must occur."""
    results = [predictor.predict(s["title"], s["text"], "logistic_regression", 0.5) for s in SAMPLES]
    assert len({r["prob_fake"] for r in results}) > 30
    assert {r["model_label"] for r in results} == {"REAL", "FAKE"}


@needs_models
def test_short_text_always_needs_verification():
    out = predictor.predict("Aliens land in Washington", "", "auto", 0.5)
    assert out["label"] == "NEEDS_VERIFICATION"
    assert any("words" in r for r in out["explanation"]["reasons"])


@needs_models
def test_low_confidence_is_marked_needs_verification():
    s = SAMPLES[0]
    strict = predictor.predict(s["title"], s["text"], "random_forest", 0.99)
    lenient = predictor.predict(s["title"], s["text"], "random_forest", 0.5)
    assert lenient["label"] == lenient["model_label"]
    if strict["confidence"] < 99:
        assert strict["label"] == "NEEDS_VERIFICATION"


@needs_models
def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        predictor.predict("", "  ", "auto", 0.8)


@needs_models
def test_explanation_lists_influential_terms():
    s = next(x for x in SAMPLES if x["label"] == "FAKE")
    out = predictor.predict(s["title"], s["text"], "logistic_regression", 0.5)
    assert out["explanation"]["fake_terms"] or out["explanation"]["real_terms"]


@needs_models
def test_unknown_model_falls_back_to_best_available():
    out = predictor.predict("Headline", SAMPLES[0]["text"], "does_not_exist", 0.5)
    assert out["model_key"] == predictor.best_model_key()


# ------------------------ metrics are genuine ------------------------------ #
@needs_models
def test_saved_metrics_match_recomputed_metrics():
    """Guards against typed-in accuracy numbers: recompute LR accuracy from the saved split."""
    from sklearn.metrics import accuracy_score

    from src.feature_extraction import load_vectorizer
    from src.preprocessing import PROCESSED_DIR, prepare_dataset
    import joblib

    if not (PROCESSED_DIR / "clean_dataset.joblib").exists():
        pytest.skip("Processed dataset cache not present (dataset CSV files needed)")
    df, _ = prepare_dataset()
    test = df[df["split"] == "test"]
    model = joblib.load(Path(__file__).resolve().parent.parent / "models" / "logistic_regression.joblib")
    X = load_vectorizer().transform(test["doc_tfidf"])
    acc = accuracy_score(test["label"], model.predict(X))
    saved = load_metrics()["models"]["logistic_regression"]["test"]["accuracy"]
    assert abs(acc - saved) < 1e-9
