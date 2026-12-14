"""Dataset loading, text cleaning and tokenisation.

The dataset is the ISOT Fake and Real News dataset (``Fake.csv`` and ``True.csv``).

Two data-quality problems are handled here because, left alone, they make a
model look far better than it really is:

1. **Source leakage.**  Every genuine article in ISOT comes from Reuters and
   begins with a dateline such as ``WASHINGTON (Reuters) -``.  A model can reach
   ~99% accuracy by only looking for the word "Reuters".  The dateline, the
   word "Reuters" and a few publisher boilerplate phrases are removed.
2. **Duplicates and title-only rows.**  Exact duplicates would land in both the
   training and test sets, and ~600 fake rows have no body text at all (while
   no real row is like that), which would teach the model "short = fake".
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

from .settings import DATASET_DIR, PROCESSED_DIR, RANDOM_STATE, TEST_SIZE

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
# "WASHINGTON/NEW YORK (Reuters) - " style datelines at the very start of a text.
_DATELINE_RE = re.compile(
    r"^\W{0,5}[A-Z][A-Za-z0-9 ,.'\u2019/&\-]{0,80}?\(\s*Reuters\s*\)\s*[-\u2013\u2014:]*\s*"
)
_REUTERS_ANYWHERE_RE = re.compile(r"\(\s*Reuters\s*\)\s*[-\u2013\u2014:]*", re.IGNORECASE)
_URL_RE = re.compile(
    r"(?:https?://|www\.)\S+|pic\.twitter\.com\S*|\b[a-z0-9\-]+\.(?:com|net|org|info|co\.uk)\b\S*",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_APOSTROPHE_RE = re.compile(r"[\u2019\u2018'`]")
_NON_LETTER_RE = re.compile(r"[^a-z]+")

# Publisher boilerplate that only identifies the website, not the content.
_BOILERPLATE_PHRASES = (
    "21st century wire",
    "21wire",
    "featured image",
    "getty images",
    "image via",
    "photo via",
    "screengrab",
    "reuters",
    "thomson",
)

STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)


def remove_source_artifacts(text: str) -> str:
    """Remove the Reuters dateline (a perfect label giveaway in this dataset)."""
    text = _DATELINE_RE.sub("", text.strip(), count=1)
    return _REUTERS_ANYWHERE_RE.sub(" ", text)


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Normalise raw news text into a string of lower-case word tokens.

    Steps: strip source artefacts -> lower-case -> drop URLs / e-mails / HTML ->
    drop apostrophes -> keep letters only -> drop one-letter tokens ->
    (optionally) drop English stop words.
    """
    if not isinstance(text, str) or not text:
        return ""
    text = remove_source_artifacts(text).lower()
    for phrase in _BOILERPLATE_PHRASES:
        text = text.replace(phrase, " ")
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _APOSTROPHE_RE.sub("", text)
    text = _NON_LETTER_RE.sub(" ", text)
    tokens = [t for t in text.split() if len(t) > 1]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return " ".join(tokens)


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Return the list of cleaned tokens (used by the LSTM and by the tests)."""
    return clean_text(text, remove_stopwords=remove_stopwords).split()


def build_document(headline: str | None, body: str | None) -> str:
    """Combine headline and body exactly the way training documents were built."""
    headline = (headline or "").strip()
    body = (body or "").strip()
    if headline and body:
        return f"{headline}. {body}"
    return headline or body


# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #
def _find_csv(directory: Path, name: str) -> Path:
    for path in directory.glob("*.csv"):
        if path.name.lower() == name.lower():
            return path
    raise FileNotFoundError(
        f"Could not find {name} in {directory}. See dataset/README.md for download instructions."
    )


def load_raw_dataset(dataset_dir: Path | str = DATASET_DIR) -> pd.DataFrame:
    """Load Fake.csv and True.csv into one DataFrame with a numeric ``label`` column."""
    dataset_dir = Path(dataset_dir)
    fake = pd.read_csv(_find_csv(dataset_dir, "Fake.csv"))
    real = pd.read_csv(_find_csv(dataset_dir, "True.csv"))
    fake["label"] = 1
    real["label"] = 0
    df = pd.concat([real, fake], ignore_index=True)
    for col in ("title", "text", "subject"):
        df[col] = df[col].fillna("").astype(str)
    return df[["title", "text", "subject", "label"]]


def prepare_dataset(
    dataset_dir: Path | str = DATASET_DIR,
    force: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Clean the dataset, remove duplicates and add a fixed train/test split.

    The result is cached in ``dataset/processed`` so the three models are always
    trained and tested on exactly the same documents.

    Returns ``(dataframe, stats)``.  ``dataframe`` has the columns
    ``title, text, subject, label, doc_tfidf, doc_seq, split``.
    """
    cache = PROCESSED_DIR / "clean_dataset.joblib"
    if cache.exists() and not force:
        payload = joblib.load(cache)
        return payload["df"], payload["stats"]

    raw = load_raw_dataset(dataset_dir)
    stats: dict = {"raw_rows": int(len(raw))}
    stats["raw_real"] = int((raw["label"] == 0).sum())
    stats["raw_fake"] = int((raw["label"] == 1).sum())

    # 1. Title-only rows carry no article body.
    has_body = raw["text"].str.strip().str.len() > 0
    stats["removed_empty_body"] = int((~has_body).sum())
    df = raw[has_body].copy()

    # 2. Clean text.  ``doc_seq`` keeps stop words (used by the LSTM), ``doc_tfidf`` drops them.
    log.info("Cleaning %d documents ...", len(df))
    combined = [build_document(t, b) for t, b in zip(df["title"], df["text"])]
    df["doc_seq"] = [clean_text(c, remove_stopwords=False) for c in combined]
    df["doc_tfidf"] = [" ".join(w for w in d.split() if w not in STOP_WORDS) for d in df["doc_seq"]]

    # 3. Very short documents are not representative of full articles.
    n_tokens = df["doc_seq"].str.count(" ") + 1
    too_short = n_tokens < 30
    stats["removed_too_short"] = int(too_short.sum())
    df = df[~too_short]

    # 4. Exact duplicates (after cleaning) would leak between train and test.
    before = len(df)
    df = df.drop_duplicates(subset="doc_seq", keep="first")
    stats["removed_duplicates"] = int(before - len(df))
    # A duplicate that appears under both labels is contradictory; drop all copies.
    conflicting = df.duplicated(subset="doc_tfidf", keep=False) & ~df.duplicated(
        subset=["doc_tfidf", "label"], keep=False
    )
    stats["removed_conflicting"] = int(conflicting.sum())
    df = df[~conflicting].reset_index(drop=True)

    # 5. Fixed, stratified split.
    idx_train, idx_test = train_test_split(
        np.arange(len(df)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"].to_numpy(),
    )
    df["split"] = "train"
    df.loc[idx_test, "split"] = "test"

    stats.update(
        clean_rows=int(len(df)),
        clean_real=int((df["label"] == 0).sum()),
        clean_fake=int((df["label"] == 1).sum()),
        train_rows=int((df["split"] == "train").sum()),
        test_rows=int((df["split"] == "test").sum()),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        source="ISOT Fake and Real News dataset (Fake.csv, True.csv)",
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"df": df, "stats": stats}, cache, compress=3)
    log.info("Prepared dataset cached at %s", cache)
    return df, stats
