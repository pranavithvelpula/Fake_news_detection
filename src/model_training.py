"""Train, test and save the fake-news models.

Run from the project root (see README.md):

    python -m src.model_training --models lr rf          # classic ML models (a few minutes)
    python -m src.model_training --models lstm           # neural network (needs tensorflow)
    python -m src.model_training --models all            # everything

Every model is trained on the same training split and scored on the same
held-out test split.  Results are written to ``models/metrics.json`` which the
web application reads - no numbers are typed in by hand anywhere.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from .evaluation import aggregate_metrics, evaluate_binary, save_metrics_part
from .feature_extraction import (
    build_tfidf_vectorizer,
    build_vocabulary,
    encode_many,
    load_vectorizer,
    save_vectorizer,
)
from .preprocessing import prepare_dataset
from .settings import MODELS_DIR, RANDOM_STATE

log = logging.getLogger("training")

LR_PATH = MODELS_DIR / "logistic_regression.joblib"
RF_PATH = MODELS_DIR / "random_forest.joblib"
LSTM_PATH = MODELS_DIR / "lstm_model.keras"
LSTM_VOCAB_PATH = MODELS_DIR / "lstm_vocab.json"
LSTM_CHECKPOINT = MODELS_DIR / "lstm_checkpoint.keras"
LSTM_STATE = MODELS_DIR / "lstm_state.json"

LSTM_SETTINGS = {"max_len": 200, "vocab_size": 20000, "embedding_dim": 64, "lstm_units": 64, "batch_size": 128}

# Subject-shift experiment: train on one set of news sections, test on *different* sections.
SHIFT_TRAIN = {"politicsNews", "politics", "left-news", "Government News", "US_News", "Middle-east"}
SHIFT_TEST = {"worldnews", "News"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _environment() -> dict:
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
    }


def _split(df):
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    return train, test


def _get_vectorizer(train_docs, rebuild: bool):
    """Fit the TF-IDF vectoriser on the *training* documents only (no test leakage)."""
    from .feature_extraction import VECTORIZER_PATH

    if VECTORIZER_PATH.exists() and not rebuild:
        return load_vectorizer()
    log.info("Fitting TF-IDF vectoriser on %d training documents ...", len(train_docs))
    started = time.time()
    vectorizer = build_tfidf_vectorizer()
    vectorizer.fit(train_docs)
    save_vectorizer(vectorizer)
    log.info("  vocabulary size %d (%.0fs)", len(vectorizer.vocabulary_), time.time() - started)
    return vectorizer


def _top_terms(names, weights, n=25, largest=True):
    order = np.argsort(weights)
    order = order[::-1][:n] if largest else order[:n]
    return [{"term": str(names[i]), "weight": round(float(weights[i]), 4)} for i in order]


# --------------------------------------------------------------------------- #
# Logistic Regression
# --------------------------------------------------------------------------- #
def train_logistic_regression(df, rebuild_vectorizer: bool = False) -> dict:
    train, test = _split(df)
    vectorizer = _get_vectorizer(train["doc_tfidf"], rebuild_vectorizer)
    X_train = vectorizer.transform(train["doc_tfidf"])
    X_test = vectorizer.transform(test["doc_tfidf"])
    y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()

    log.info("Training Logistic Regression (3-fold CV over C) ...")
    started = time.time()
    search = GridSearchCV(
        LogisticRegression(solver="liblinear", max_iter=300, random_state=RANDOM_STATE),
        param_grid={"C": [0.5, 5, 50]},
        cv=3,
        scoring="f1",
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    train_seconds = time.time() - started

    prob_fake = model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_binary(y_test, prob_fake)
    train_metrics = evaluate_binary(y_train, model.predict_proba(X_train)[:, 1])

    names = vectorizer.get_feature_names_out()
    coef = model.coef_[0]
    result = {
        "key": "logistic_regression",
        "test": test_metrics,
        "train_accuracy": train_metrics["accuracy"],
        "train_seconds": round(train_seconds, 1),
        "n_train": int(len(y_train)),
        "n_features": int(X_train.shape[1]),
        "params": {"best_C": float(search.best_params_["C"]), "solver": "liblinear", "tfidf": "1-2 grams, 30k features"},
        "top_fake_terms": _top_terms(names, coef, largest=True),
        "top_real_terms": _top_terms(names, coef, largest=False),
        "environment": _environment(),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, LR_PATH, compress=3)
    save_metrics_part("logistic_regression", result)
    log.info(
        "LR  accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f (%.0fs)",
        test_metrics["accuracy"], test_metrics["precision"], test_metrics["recall"], test_metrics["f1"], train_seconds,
    )
    return result


# --------------------------------------------------------------------------- #
# Random Forest
# --------------------------------------------------------------------------- #
RF_PARAMS = dict(n_estimators=120, max_depth=60, min_samples_leaf=2, max_features="sqrt", n_jobs=-1)


def train_random_forest(df, rebuild_vectorizer: bool = False) -> dict:
    train, test = _split(df)
    vectorizer = _get_vectorizer(train["doc_tfidf"], rebuild_vectorizer)
    X_train = vectorizer.transform(train["doc_tfidf"])
    X_test = vectorizer.transform(test["doc_tfidf"])
    y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()

    log.info("Training Random Forest (%d trees) ...", RF_PARAMS["n_estimators"])
    started = time.time()
    model = RandomForestClassifier(random_state=RANDOM_STATE, **RF_PARAMS)
    model.fit(X_train, y_train)
    train_seconds = time.time() - started

    prob_fake = model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_binary(y_test, prob_fake)
    train_acc = float((model.predict(X_train) == y_train).mean())

    names = vectorizer.get_feature_names_out()
    result = {
        "key": "random_forest",
        "test": test_metrics,
        "train_accuracy": train_acc,
        "train_seconds": round(train_seconds, 1),
        "n_train": int(len(y_train)),
        "n_features": int(X_train.shape[1]),
        "params": {k: v for k, v in RF_PARAMS.items() if k != "n_jobs"},
        "top_important_terms": _top_terms(names, model.feature_importances_, n=25, largest=True),
        "environment": _environment(),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    joblib.dump(model, RF_PATH, compress=3)
    save_metrics_part("random_forest", result)
    log.info(
        "RF  accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f (%.0fs)",
        test_metrics["accuracy"], test_metrics["precision"], test_metrics["recall"], test_metrics["f1"], train_seconds,
    )
    return result


# --------------------------------------------------------------------------- #
# LSTM (advanced model)
# --------------------------------------------------------------------------- #
def _build_lstm(vocab_size: int, cfg: dict):
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential(
        [
            layers.Input(shape=(cfg["max_len"],), dtype="int32"),
            layers.Embedding(vocab_size + 2, cfg["embedding_dim"], mask_zero=True),
            layers.LSTM(cfg["lstm_units"], dropout=0.2),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def train_lstm(df, epochs: int = 3, resume: bool = False, time_budget: float | None = None) -> dict | None:
    """Train the LSTM with a hand-written loop so training can be paused and resumed.

    ``time_budget`` (seconds) pauses training safely after that long; run the
    command again with ``--resume`` to continue exactly where it stopped.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
        from tensorflow import keras
    except ImportError:
        log.error("TensorFlow is not installed. Run:  pip install -r requirements-advanced.txt")
        return None

    cfg = dict(LSTM_SETTINGS)
    train, test = _split(df)
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    # Vocabulary comes from the training split only.
    train_tokens = [d.split() for d in train["doc_seq"]]
    test_tokens = [d.split() for d in test["doc_seq"]]
    if resume and LSTM_VOCAB_PATH.exists():
        vocab = json.loads(LSTM_VOCAB_PATH.read_text(encoding="utf-8"))
    else:
        vocab = build_vocabulary(train_tokens, max_words=cfg["vocab_size"])
        LSTM_VOCAB_PATH.write_text(json.dumps(vocab), encoding="utf-8")
    log.info("LSTM vocabulary: %d words", len(vocab))

    X_all = encode_many(train_tokens, vocab, cfg["max_len"])
    y_all = train["label"].to_numpy().astype("float32")
    # 10% of the training split is held out for validation (the test split stays untouched).
    perm = np.random.RandomState(RANDOM_STATE).permutation(len(X_all))
    n_val = int(0.1 * len(perm))
    val_idx, fit_idx = perm[:n_val], perm[n_val:]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    X_fit, y_fit = X_all[fit_idx], y_all[fit_idx]

    state = {"epoch": 0, "batch": 0, "running_loss": 0.0, "running_acc": 0.0, "history": [], "train_seconds": 0.0}
    if resume and LSTM_CHECKPOINT.exists() and LSTM_STATE.exists():
        model = keras.models.load_model(LSTM_CHECKPOINT)
        state = json.loads(LSTM_STATE.read_text(encoding="utf-8"))
        log.info("Resuming LSTM at epoch %d, batch %d", state["epoch"] + 1, state["batch"])
    else:
        model = _build_lstm(len(vocab), cfg)

    bs = cfg["batch_size"]
    n_batches = int(np.ceil(len(X_fit) / bs))
    started = time.time()
    last_log = started

    def save_progress():
        model.save(LSTM_CHECKPOINT)
        state["train_seconds"] = round(state["train_seconds"] + (time.time() - started), 1)
        LSTM_STATE.write_text(json.dumps(state), encoding="utf-8")

    while state["epoch"] < epochs:
        order = np.random.RandomState(RANDOM_STATE + state["epoch"]).permutation(len(X_fit))
        for b in range(state["batch"], n_batches):
            idx = order[b * bs : (b + 1) * bs]
            loss, acc = model.train_on_batch(X_fit[idx], y_fit[idx])
            state["running_loss"] += float(loss) * len(idx)
            state["running_acc"] += float(acc) * len(idx)
            state["batch"] = b + 1
            if time.time() - last_log > 30:
                last_log = time.time()
                log.info("  epoch %d/%d  batch %d/%d  loss=%.4f", state["epoch"] + 1, epochs, b + 1, n_batches, float(loss))
            if time_budget and time.time() - started > time_budget:
                save_progress()
                log.warning("Time budget reached - progress saved. Re-run with --resume to continue.")
                return None
        seen = len(X_fit)
        val_loss, val_acc = model.evaluate(X_val, y_val, batch_size=256, verbose=0)
        state["history"].append(
            {
                "epoch": state["epoch"] + 1,
                "loss": round(state["running_loss"] / seen, 5),
                "accuracy": round(state["running_acc"] / seen, 5),
                "val_loss": round(float(val_loss), 5),
                "val_accuracy": round(float(val_acc), 5),
            }
        )
        log.info("Epoch %d/%d finished: %s", state["epoch"] + 1, epochs, state["history"][-1])
        state.update(epoch=state["epoch"] + 1, batch=0, running_loss=0.0, running_acc=0.0)
        save_progress()
        started = time.time()  # train_seconds was already accumulated by save_progress

    # --- finished: final evaluation on the untouched test split ---
    X_test = encode_many(test_tokens, vocab, cfg["max_len"])
    y_test = test["label"].to_numpy()
    prob_fake = model.predict(X_test, batch_size=256, verbose=0).ravel()
    test_metrics = evaluate_binary(y_test, prob_fake)
    model.save(LSTM_PATH)

    result = {
        "key": "lstm",
        "test": test_metrics,
        "train_seconds": round(state["train_seconds"], 1),
        "n_train": int(len(X_fit)),
        "n_validation": int(len(X_val)),
        "n_features": int(len(vocab)),
        "params": {**cfg, "epochs": epochs, "architecture": "Embedding -> LSTM -> Dense -> Dropout -> Sigmoid"},
        "history": state["history"],
        "environment": {**_environment(), "tensorflow": tf.__version__},
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_metrics_part("lstm", result)
    for leftover in (LSTM_CHECKPOINT, LSTM_STATE):
        leftover.unlink(missing_ok=True)
    log.info(
        "LSTM accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f",
        test_metrics["accuracy"], test_metrics["precision"], test_metrics["recall"], test_metrics["f1"],
    )
    return result


# --------------------------------------------------------------------------- #
# Generalisation experiment
# --------------------------------------------------------------------------- #
def run_subject_shift(df, which=("logistic_regression", "random_forest")) -> None:
    """Train on some news sections and test on different ones.

    A model that only memorised topics or one website's habits will score much
    lower here than on the random test split, so this is a more honest estimate
    of how it behaves on unfamiliar material.
    """
    train = df[df["subject"].isin(SHIFT_TRAIN)]
    test = df[df["subject"].isin(SHIFT_TEST)]
    log.info("Subject-shift experiment: train=%d test=%d", len(train), len(test))
    vectorizer = build_tfidf_vectorizer()
    X_train = vectorizer.fit_transform(train["doc_tfidf"])
    X_test = vectorizer.transform(test["doc_tfidf"])
    y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()

    for key in which:
        started = time.time()
        if key == "logistic_regression":
            best_c = 5.0
            part = json.loads((MODELS_DIR / "metrics_parts" / "logistic_regression.json").read_text()) \
                if (MODELS_DIR / "metrics_parts" / "logistic_regression.json").exists() else None
            if part:
                best_c = part["params"]["best_C"]
            model = LogisticRegression(C=best_c, solver="liblinear", max_iter=300, random_state=RANDOM_STATE)
        elif key == "random_forest":
            model = RandomForestClassifier(random_state=RANDOM_STATE, **RF_PARAMS)
        else:
            continue
        model.fit(X_train, y_train)
        metrics = evaluate_binary(y_test, model.predict_proba(X_test)[:, 1])
        save_metrics_part(
            f"shift_{key}",
            {
                "test": metrics,
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
                "train_sections": sorted(SHIFT_TRAIN),
                "test_sections": sorted(SHIFT_TEST),
                "train_seconds": round(time.time() - started, 1),
            },
        )
        log.info("  shift %-20s accuracy=%.4f f1=%.4f", key, metrics["accuracy"], metrics["f1"])


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the fake-news models.")
    parser.add_argument("--models", nargs="+", default=["lr", "rf"], help="lr rf lstm shift all (default: lr rf)")
    parser.add_argument("--rebuild-data", action="store_true", help="re-clean the CSV files instead of using the cache")
    parser.add_argument("--rebuild-vectorizer", action="store_true", help="refit the TF-IDF vectoriser")
    parser.add_argument("--epochs", type=int, default=3, help="LSTM epochs (default 3)")
    parser.add_argument("--resume", action="store_true", help="continue a paused LSTM training run")
    parser.add_argument("--time-budget", type=float, default=None, help="pause LSTM training after N seconds")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    wanted = set(args.models)
    if "all" in wanted:
        wanted = {"lr", "rf", "lstm", "shift"}

    df, stats = prepare_dataset(force=args.rebuild_data)
    save_metrics_part("dataset", stats)
    log.info(
        "Dataset: %d clean articles (%d real / %d fake); train=%d test=%d",
        stats["clean_rows"], stats["clean_real"], stats["clean_fake"], stats["train_rows"], stats["test_rows"],
    )

    if "lr" in wanted:
        train_logistic_regression(df, args.rebuild_vectorizer or args.rebuild_data)
    if "rf" in wanted:
        train_random_forest(df, False)
    if "shift" in wanted:
        run_subject_shift(df)
    if "lstm" in wanted:
        train_lstm(df, epochs=args.epochs, resume=args.resume, time_budget=args.time_budget)

    aggregate_metrics()
    log.info("Metrics written to models/metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
