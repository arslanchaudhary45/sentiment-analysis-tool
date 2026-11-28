#!/usr/bin/env python3
"""Sentiment Analysis Tool — web UI (Flask).

Thin routes only: each handler parses and validates its HTTP input,
calls one service function from :mod:`sentiment`, then renders a page
or redirects. All rules (lexicon scoring, batch summary, storage)
live in ``sentiment.py``; nothing about sentiment is decided here.

Run it with:

    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000 in your browser.
The command-line app still works: python3 sentiment.py --help
"""

from __future__ import annotations

import os
import sys

from flask import Flask, flash, redirect, render_template, request, url_for

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sentiment

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-key")

APP_NAME = "Sentiment Analysis Tool"
APP_TAGLINE = "Classify text reviews as positive, negative or neutral"


@app.context_processor
def inject_globals() -> dict:
    """Make the app name and tagline available to every template."""
    return {"app_name": APP_NAME, "app_tagline": APP_TAGLINE}


@app.route("/")
def index() -> str:
    """Dashboard: stats, classify form, batch form, saved reviews."""
    reviews = sentiment.list_reviews()
    stats = sentiment.review_stats()
    return render_template("index.html", reviews=reviews, stats=stats,
                           result=None, batch=None, text="")


@app.route("/classify", methods=["POST"])
def classify() -> str:
    """Classify one pasted review and show the result."""
    try:
        text = request.form.get("text", "")
        result = sentiment.classify(text)
    except sentiment.SentimentError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    reviews = sentiment.list_reviews()
    stats = sentiment.review_stats()
    return render_template("index.html", reviews=reviews, stats=stats,
                           result={"text": text, **result},
                           batch=None, text=text)


@app.route("/batch", methods=["POST"])
def batch() -> str:
    """Classify many reviews (one per line) and show the summary."""
    try:
        batch = sentiment.analyze_batch(
            request.form.get("texts", "").splitlines())
    except sentiment.SentimentError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    reviews = sentiment.list_reviews()
    stats = sentiment.review_stats()
    return render_template("index.html", reviews=reviews, stats=stats,
                           result=None, batch=batch, text="")


@app.route("/save", methods=["POST"])
def save() -> str:
    """Classify and save a review, then go back."""
    try:
        review = sentiment.add_review(request.form.get("text", ""))
    except sentiment.SentimentError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    flash(f"Saved review [{review['id']}]: {review['label']} "
          f"(score {review['score']}).", "success")
    return redirect(url_for("index"))


@app.route("/delete/<int:review_id>", methods=["POST"])
def delete(review_id: int) -> str:
    """Delete a saved review, then go back to the list."""
    try:
        review = sentiment.delete_review(review_id)
    except sentiment.SentimentError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    flash(f"Deleted review [{review['id']}].", "success")
    return redirect(url_for("index"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port)
