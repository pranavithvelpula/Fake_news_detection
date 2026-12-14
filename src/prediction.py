"""Load the trained models and score new articles.

IMPORTANT - what a "prediction" means here
------------------------------------------
The models learn which *wording and writing style* is typical of articles
labelled REAL or FAKE in the training data (2015-2018 English political news).
They do **not** look up facts, check sources or know what happened in the world.
A confident "REAL" can still be wrong (or a false story written in a sober
style), and a confident "FAKE" can be an opinion piece or satire.
The result is therefore always presented as a *model prediction*, never as
factual verification, and low-confidence results are labelled NEEDS_VERIFICATION.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import warnings

import joblib
import numpy as np

from .evaluation import load_metrics
from .feature_extraction import VECTORIZER_PATH, encode_tokens
from .preprocessing import build_document, clean_text
from .settings import LABELS, MIN_WORDS_FOR_VERDICT, MODEL_KEYS, MODEL_NAMES, MODELS_DIR

log = logging.getLogger(__name__)

# Keras prints a harmless notice about masking when the saved LSTM is loaded.
warnings.filterwarnings("ignore", message=".*passed an input with a mask.*")

LR_PATH = MODELS_DIR / "logistic_regression.joblib"
RF_PATH = MODELS_DIR / "random_forest.joblib"
LSTM_PATH = MODELS_DIR / "lstm_model.keras"
LSTM_VOCAB_PATH = MODELS_DIR / "lstm_vocab.json"
LSTM_MAX_LEN = 200

DEFAULT_THRESHOLD = 0.80

DISCLAIMER = (
    "This is a machine-learning prediction based on writing style and vocabulary learned from "
    "a 2015-2018 dataset of English political news. It is not fact-checking: the system does not "
    "check claims, sources or events. Always confirm important stories with trusted outlets or "
    "fact-checking organisations."
)

CLICKBAIT_TERMS = (
    "breaking", "shocking", "bombshell", "you won't believe", "you wont believe", "must see", "must watch",
    "exposed", "destroyed", "slams", "epic", "meltdown", "outrageous", "unbelievable", "wake up", "share this",
)
ATTRIBUTION_TERMS = ("said", "according to", "told reporters", "told", "reported", "spokesman", "spokeswoman", "statement")


class PredictionError(Exception):
    """Raised when no usable model is available."""


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


class FakeNewsPredictor:
    """Lazy-loading wrapper around the three trained models."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._vectorizer = None
        self._models: dict = {}
        self._lstm_vocab: dict | None = None
        self._errors: dict[str, str] = {}
        self._metrics_cache = (None, None)  # (mtime, data)

    # ------------------------------------------------------------------ #
    # Metrics / availability
    # ------------------------------------------------------------------ #
    def metrics(self) -> dict | None:
        from .settings import METRICS_PATH

        try:
            mtime = METRICS_PATH.stat().st_mtime
        except OSError:
            return None
        if self._metrics_cache[0] != mtime:
            self._metrics_cache = (mtime, load_metrics())
        return self._metrics_cache[1]

    def _file_ok(self, key: str) -> bool:
        if key == "logistic_regression":
            return LR_PATH.exists() and VECTORIZER_PATH.exists()
        if key == "random_forest":
            return RF_PATH.exists() and VECTORIZER_PATH.exists()
        if key == "lstm":
            return LSTM_PATH.exists() and LSTM_VOCAB_PATH.exists()
        return False

    def available_models(self) -> list[dict]:
        """Describe every model: is it trained, loadable, and how well did it test?"""
        metrics = (self.metrics() or {}).get("models", {})
        out = []
        for key in MODEL_KEYS:
            info = {"key": key, "name": MODEL_NAMES[key], "available": False, "reason": ""}
            if not self._file_ok(key):
                info["reason"] = "Not trained yet"
            elif key == "lstm" and not _tensorflow_installed():
                info["reason"] = "TensorFlow is not installed"
            elif key in self._errors:
                info["reason"] = self._errors[key]
            else:
                info["available"] = True
            if key in metrics:
                info["f1"] = metrics[key]["test"]["f1"]
                info["accuracy"] = metrics[key]["test"]["accuracy"]
            out.append(info)
        return out

    def best_model_key(self) -> str | None:
        available = {m["key"] for m in self.available_models() if m["available"]}
        if not available:
            return None
        best = (self.metrics() or {}).get("best_model")
        if best in available:
            return best
        for key in MODEL_KEYS:
            if key in available:
                return key
        return None

    def resolve_model(self, requested: str | None) -> str:
        available = {m["key"] for m in self.available_models() if m["available"]}
        if requested in available:
            return requested
        best = self.best_model_key()
        if best is None:
            raise PredictionError(
                "No trained model was found. Train the models first: python -m src.model_training --models lr rf"
            )
        return best

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def _get_vectorizer(self):
        if self._vectorizer is None:
            self._vectorizer = joblib.load(VECTORIZER_PATH)
        return self._vectorizer

    def _get_model(self, key: str):
        with self._lock:
            if key in self._models:
                return self._models[key]
            try:
                if key == "logistic_regression":
                    model = joblib.load(LR_PATH)
                elif key == "random_forest":
                    model = joblib.load(RF_PATH)
                elif key == "lstm":
                    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
                    from tensorflow import keras

                    model = keras.models.load_model(LSTM_PATH)
                    self._lstm_vocab = json.loads(LSTM_VOCAB_PATH.read_text(encoding="utf-8"))
                else:
                    raise PredictionError(f"Unknown model '{key}'")
            except PredictionError:
                raise
            except Exception as exc:  # version mismatch, corrupt file, ...
                self._errors[key] = "Could not be loaded - retrain it (see README)"
                log.exception("Failed to load model %s", key)
                raise PredictionError(
                    f"The {MODEL_NAMES[key]} model could not be loaded ({exc.__class__.__name__}). "
                    "Retrain it with: python -m src.model_training --models all"
                ) from exc
            self._models[key] = model
            return model

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #
    def _prob_fake(self, key: str, doc: str) -> float:
        if key in ("logistic_regression", "random_forest"):
            model = self._get_model(key)
            tfidf_doc = clean_text(doc, remove_stopwords=True)
            X = self._get_vectorizer().transform([tfidf_doc])
            return float(model.predict_proba(X)[0, 1])
        model = self._get_model("lstm")
        tokens = clean_text(doc, remove_stopwords=False).split()
        arr = encode_tokens(tokens, self._lstm_vocab, LSTM_MAX_LEN)[None, :]
        with self._lock:
            return float(model.predict(arr, verbose=0).ravel()[0])

    def _term_contributions(self, doc: str, top_n: int = 8) -> dict:
        """Which words pushed the Logistic Regression score toward FAKE or REAL."""
        if "logistic_regression" not in {m["key"] for m in self.available_models() if m["available"]}:
            return {"fake_terms": [], "real_terms": []}
        model = self._get_model("logistic_regression")
        vec = self._get_vectorizer()
        X = vec.transform([clean_text(doc, remove_stopwords=True)]).tocoo()
        if X.nnz == 0:
            return {"fake_terms": [], "real_terms": []}
        names = vec.get_feature_names_out()
        contrib = X.data * model.coef_[0][X.col]
        order = np.argsort(contrib)
        real = [(names[X.col[i]], float(contrib[i])) for i in order[:top_n] if contrib[i] < 0]
        fake = [(names[X.col[i]], float(contrib[i])) for i in order[::-1][:top_n] if contrib[i] > 0]
        return {
            "fake_terms": [{"term": t, "score": round(s, 3)} for t, s in fake],
            "real_terms": [{"term": t, "score": round(abs(s), 3)} for t, s in real],
        }

    @staticmethod
    def style_indicators(headline: str, body: str) -> list[dict]:
        """Simple, transparent writing-style measurements (not used by the models)."""
        text = build_document(headline, body)
        words = re.findall(r"[A-Za-z']+", text)
        total = max(len(words), 1)
        caps = [w for w in words if len(w) >= 3 and w.isupper()]
        caps_ratio = len(caps) / total
        lowered = text.lower()
        clickbait = [t for t in CLICKBAIT_TERMS if t in lowered]
        attributions = sum(lowered.count(t) for t in ATTRIBUTION_TERMS[:3])
        exclaim = text.count("!")
        return [
            {
                "label": "Words in ALL CAPS",
                "value": f"{caps_ratio * 100:.1f}%",
                "flag": caps_ratio > 0.05,
                "note": "Heavy capitalisation is common in sensational writing.",
            },
            {
                "label": "Exclamation marks",
                "value": str(exclaim),
                "flag": exclaim >= 3,
                "note": "Neutral reporting rarely uses many exclamation marks.",
            },
            {
                "label": "Sensational wording",
                "value": ", ".join(clickbait[:4]) if clickbait else "none found",
                "flag": bool(clickbait),
                "note": "Words such as 'shocking' or 'bombshell' are typical of clickbait.",
            },
            {
                "label": "Attributions (said / according to / told)",
                "value": str(attributions),
                "flag": attributions == 0 and total > 120,
                "note": "Longer news articles normally say who provided the information.",
            },
        ]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def predict(
        self,
        headline: str,
        body: str,
        model_key: str | None = "auto",
        threshold: float = DEFAULT_THRESHOLD,
    ) -> dict:
        """Score one article and return the verdict plus an explanation."""
        doc = build_document(headline, body)
        if not doc.strip():
            raise ValueError("Nothing to analyse: provide a headline, an article, or both.")
        threshold = min(max(float(threshold), 0.5), 0.99)

        key = self.resolve_model(None if model_key in (None, "auto") else model_key)
        prob_fake = self._prob_fake(key, doc)
        prob_real = 1.0 - prob_fake
        model_label = LABELS[1] if prob_fake >= 0.5 else LABELS[0]
        confidence = max(prob_fake, prob_real)
        words = _word_count(doc)

        reasons: list[str] = []
        if words < MIN_WORDS_FOR_VERDICT:
            reasons.append(
                f"Only {words} words were provided. The models were trained on full articles "
                f"(at least {MIN_WORDS_FOR_VERDICT} words are needed for a verdict)."
            )
        if confidence < threshold:
            reasons.append(
                f"The model's confidence ({confidence * 100:.1f}%) is below your threshold ({threshold * 100:.0f}%)."
            )
        label = "NEEDS_VERIFICATION" if reasons else model_label

        # Cross-check with every other available model.
        others = []
        for info in self.available_models():
            if not info["available"] or info["key"] == key:
                continue
            try:
                p = self._prob_fake(info["key"], doc)
            except Exception:  # an optional model failing must never break the analysis
                log.exception("Secondary model %s failed", info["key"])
                continue
            others.append(
                {
                    "key": info["key"],
                    "name": info["name"],
                    "label": LABELS[1] if p >= 0.5 else LABELS[0],
                    "confidence": round(max(p, 1 - p) * 100, 1),
                }
            )
        disagree = [o for o in others if o["label"] != model_label]

        warnings = []
        if disagree:
            names = ", ".join(o["name"] for o in disagree)
            warnings.append(f"Other models disagree with this result: {names}. Treat it with extra caution.")
        if headline and not body.strip():
            warnings.append("Only a headline was supplied; paste the full article text for a more reliable prediction.")

        terms = self._term_contributions(doc)
        model_name = MODEL_NAMES[key]
        lean = "fake-like" if model_label == "FAKE" else "real-like"
        if label == "NEEDS_VERIFICATION":
            summary = (
                f"{model_name} leans {lean} ({confidence * 100:.1f}% confidence), but this is not strong enough "
                "to call. Check the story against reliable sources before sharing or trusting it."
            )
        else:
            summary = (
                f"{model_name} rates this text as {lean} with {confidence * 100:.1f}% confidence, because its "
                "wording and style resemble the "
                f"{'genuine news' if label == 'REAL' else 'fake news'} articles it was trained on. "
                "This does not confirm whether the claims are true."
            )

        return {
            "label": label,
            "model_label": model_label,
            "confidence": round(confidence * 100, 2),
            "prob_real": round(prob_real * 100, 2),
            "prob_fake": round(prob_fake * 100, 2),
            "model_key": key,
            "model_name": model_name,
            "word_count": words,
            "threshold": round(threshold * 100, 0),
            "explanation": {
                "summary": summary,
                "reasons": reasons,
                "warnings": warnings,
                "fake_terms": terms["fake_terms"],
                "real_terms": terms["real_terms"],
                "style": self.style_indicators(headline, body),
                "other_models": others,
                "disclaimer": DISCLAIMER,
            },
        }


def _tensorflow_installed() -> bool:
    import importlib.util

    return importlib.util.find_spec("tensorflow") is not None


_predictor: FakeNewsPredictor | None = None
_predictor_lock = threading.Lock()


def get_predictor() -> FakeNewsPredictor:
    """Process-wide predictor (models are loaded once, on first use)."""
    global _predictor
    with _predictor_lock:
        if _predictor is None:
            _predictor = FakeNewsPredictor()
        return _predictor
