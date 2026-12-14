"""Shared paths and constants for the machine-learning code.

Nothing in this module depends on Flask or MySQL, so the ML pipeline can be
trained and tested on its own from the command line.
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
PROCESSED_DIR = DATASET_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
METRICS_PARTS_DIR = MODELS_DIR / "metrics_parts"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Class encoding used everywhere: 0 = REAL, 1 = FAKE (FAKE is the "positive" class).
LABELS = {0: "REAL", 1: "FAKE"}

MODEL_KEYS = ("logistic_regression", "random_forest", "lstm")
MODEL_NAMES = {
    "logistic_regression": "Logistic Regression (TF-IDF)",
    "random_forest": "Random Forest (TF-IDF)",
    "lstm": "LSTM neural network",
}

# Texts shorter than this (headline + article, in words) are never given a
# confident verdict, because the models were trained on full articles.
MIN_WORDS_FOR_VERDICT = 40
