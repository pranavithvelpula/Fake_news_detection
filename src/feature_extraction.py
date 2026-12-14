"""Turn cleaned text into numbers.

* TF-IDF vectors (uni-grams + bi-grams) for Logistic Regression and Random Forest.
* Integer word-index sequences for the LSTM.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .settings import MODELS_DIR

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"

PAD_ID = 0
OOV_ID = 1


# --------------------------------------------------------------------------- #
# TF-IDF
# --------------------------------------------------------------------------- #
def build_tfidf_vectorizer(max_features: int = 30000) -> TfidfVectorizer:
    """TF-IDF over word uni-grams and bi-grams.

    ``sublinear_tf`` dampens very frequent words, ``min_df`` removes typos and
    rare names, ``max_df`` removes words that appear in almost every article.
    """
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=5,
        max_df=0.85,
        sublinear_tf=True,
        dtype=np.float32,
    )


def save_vectorizer(vectorizer: TfidfVectorizer) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH, compress=3)


def load_vectorizer() -> TfidfVectorizer:
    return joblib.load(VECTORIZER_PATH)


# --------------------------------------------------------------------------- #
# Sequences for the LSTM
# --------------------------------------------------------------------------- #
def build_vocabulary(token_docs: Iterable[Sequence[str]], max_words: int = 20000, min_count: int = 3) -> dict:
    """Map the most frequent words to integer ids (0 = padding, 1 = unknown)."""
    counts: Counter = Counter()
    for tokens in token_docs:
        counts.update(tokens)
    vocab = {}
    for word, count in counts.most_common(max_words):
        if count < min_count:
            break
        vocab[word] = len(vocab) + 2
    return vocab


def encode_tokens(tokens: Sequence[str], vocab: dict, max_len: int) -> np.ndarray:
    """Encode one document: keep the first ``max_len`` tokens, left-pad with zeros."""
    ids = [vocab.get(tok, OOV_ID) for tok in tokens[:max_len]]
    out = np.zeros(max_len, dtype=np.int32)
    if ids:
        out[-len(ids):] = ids
    return out


def encode_many(token_docs: Iterable[Sequence[str]], vocab: dict, max_len: int) -> np.ndarray:
    return np.stack([encode_tokens(t, vocab, max_len) for t in token_docs])
