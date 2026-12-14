"""News analysis: submit a headline/article, get a model prediction and explanation."""
from __future__ import annotations

import json
import re

from flask import Blueprint, abort, current_app, flash, g, redirect, render_template, request, url_for

from authentication.utils import login_required
from database.db_connection import execute, query_one
from src.prediction import PredictionError, get_predictor

from .common import decode_explanation, get_user_settings

bp = Blueprint("news_analysis", __name__)

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean_input(value: str) -> str:
    return _CONTROL.sub("", value or "").replace("\r\n", "\n").strip()


def _render_form(result=None, headline="", article="", model=None, errors=None, status=200):
    predictor = get_predictor()
    models = predictor.available_models()
    settings = get_user_settings(g.user["id"])
    return (
        render_template(
            "app/analyze.html",
            result=result,
            models=models,
            any_model=any(m["available"] for m in models),
            headline=headline,
            article=article,
            selected_model=model or settings["preferred_model"],
            threshold=int(round(settings["verification_threshold"] * 100)),
            errors=errors or {},
            max_headline=current_app.config["MAX_HEADLINE_CHARS"],
            max_article=current_app.config["MAX_ARTICLE_CHARS"],
        ),
        status,
    )


@bp.route("/analyze", methods=["GET", "POST"])
@login_required
def analyze():
    if request.method == "GET":
        return _render_form()

    headline = _clean_input(request.form.get("headline", ""))
    article = _clean_input(request.form.get("article", ""))
    model = request.form.get("model", "auto")
    errors = {}

    max_h = current_app.config["MAX_HEADLINE_CHARS"]
    max_a = current_app.config["MAX_ARTICLE_CHARS"]
    if not headline and not article:
        errors["form"] = "Enter a headline, an article, or both."
    if len(headline) > max_h:
        errors["headline"] = f"The headline is too long ({len(headline)} characters). The limit is {max_h}."
    if len(article) > max_a:
        errors["article"] = f"The article is too long ({len(article):,} characters). The limit is {max_a:,}."
    if not errors and len(headline) + len(article) < 10:
        errors["form"] = "That is too short to analyse. Add more text."
    valid_models = {"auto"} | {m["key"] for m in get_predictor().available_models() if m["available"]}
    if model not in valid_models:
        errors["model"] = "Choose one of the available models."
    if errors:
        return _render_form(headline=headline, article=article, model=model, errors=errors, status=400)

    settings = get_user_settings(g.user["id"])
    try:
        result = get_predictor().predict(headline, article, model, settings["verification_threshold"])
    except PredictionError as exc:
        return _render_form(headline=headline, article=article, model=model, errors={"form": str(exc)}, status=503)

    analysis_id, _ = execute(
        "INSERT INTO analysis_history "
        "(user_id, headline, article_text, prediction, model_prediction, confidence, prob_real, prob_fake, "
        " model_used, word_count, explanation) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (
            g.user["id"],
            headline,
            article,
            result["label"],
            result["model_label"],
            result["confidence"],
            result["prob_real"],
            result["prob_fake"],
            result["model_name"],
            result["word_count"],
            json.dumps({**result["explanation"], "threshold": result["threshold"]}),
        ),
    )
    return redirect(url_for("news_analysis.view_result", analysis_id=analysis_id))


@bp.route("/analyze/<int:analysis_id>")
@login_required
def view_result(analysis_id: int):
    # The user_id condition is what stops one user from opening another user's record.
    row = query_one(
        "SELECT id, headline, article_text, prediction, model_prediction, confidence, prob_real, prob_fake, "
        "       model_used, word_count, explanation, created_at "
        "FROM analysis_history WHERE id = %s AND user_id = %s",
        (analysis_id, g.user["id"]),
    )
    if row is None:
        abort(404)
    row["explanation"] = decode_explanation(row["explanation"])
    return _render_form(result=row, headline="", article="")
