"""Small helpers shared by the page blueprints."""
from __future__ import annotations

import json

from database.db_connection import query_one

ALLOWED_PREDICTIONS = ("REAL", "FAKE", "NEEDS_VERIFICATION")
PREDICTION_LABELS = {
    "REAL": "Likely real",
    "FAKE": "Likely fake",
    "NEEDS_VERIFICATION": "Needs verification",
}


def get_user_settings(user_id: int) -> dict:
    row = query_one(
        "SELECT preferred_model, verification_threshold FROM user_settings WHERE user_id = %s", (user_id,)
    )
    if row is None:  # accounts created before settings existed
        return {"preferred_model": "auto", "verification_threshold": 0.80}
    return {"preferred_model": row["preferred_model"], "verification_threshold": float(row["verification_threshold"])}


def decode_explanation(raw) -> dict:
    """MySQL returns JSON columns as text; turn it back into a dict."""
    if not raw:
        return {}
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {}


def to_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
