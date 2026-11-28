#!/usr/bin/env python3
"""Sentiment Analysis Tool — classify text reviews as positive,
negative or neutral.

Architecture
------------
This module is the **service layer**: pure functions that own the
data and the rules (lexicon-based sentiment scoring with
intensifiers and negation handling). They raise
:class:`SentimentError` on bad input instead of printing or exiting,
so the command-line app and the Flask web app (``app.py``) can both
use them.

The ``cmd_*`` functions at the bottom are thin command-line wrappers.
``app.py`` does the same for HTTP requests.

Analyzed reviews are stored in ``reviews.json`` next to this file.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "reviews.json")

POSITIVE = {
    "love": 2.0, "loved": 2.0, "amazing": 2.0, "excellent": 2.0,
    "great": 1.5, "fantastic": 2.0, "wonderful": 1.8, "best": 1.8,
    "good": 1.0, "nice": 1.0, "happy": 1.5, "pleased": 1.5,
    "satisfied": 1.5, "perfect": 2.0, "awesome": 2.0, "brilliant": 1.8,
    "enjoyed": 1.5, "enjoy": 1.2, "like": 1.0, "liked": 1.0,
    "beautiful": 1.5, "impressive": 1.5, "helpful": 1.2, "friendly": 1.2,
    "clean": 1.0, "comfortable": 1.2, "delicious": 1.8, "fast": 1.0,
    "easy": 1.0, "recommend": 1.5, "superb": 2.0, "outstanding": 2.0,
    "smooth": 1.0, "reliable": 1.2, "affordable": 1.0, "worth": 1.0,
    "fun": 1.2, "exciting": 1.2, "fresh": 1.0, "quality": 1.0,
    "glad": 1.2, "thank": 1.0, "thanks": 1.0, "super": 1.2,
}
NEGATIVE = {
    "hate": -2.0, "hated": -2.0, "terrible": -2.0, "awful": -2.0,
    "worst": -2.0, "bad": -1.5, "poor": -1.5, "horrible": -2.0,
    "disappointed": -1.8, "disappointing": -1.8, "sad": -1.2,
    "angry": -1.5, "frustrated": -1.5, "annoying": -1.5, "boring": -1.5,
    "slow": -1.2, "broken": -1.8, "useless": -1.8, "waste": -1.5,
    "rude": -1.5, "dirty": -1.5, "uncomfortable": -1.2, "expensive": -1.0,
    "overpriced": -1.5, "late": -1.0, "wrong": -1.2, "failed": -1.5,
    "fail": -1.2, "problem": -1.0, "problems": -1.0, "issue": -1.0,
    "issues": -1.0, "never": -1.0, "avoid": -1.5, "regret": -1.5,
    "mediocre": -1.2, "dull": -1.0, "confusing": -1.2, "hard": -0.8,
    "difficult": -1.0, "unhappy": -1.5, "upset": -1.5, "scam": -2.0,
    "fake": -1.5, "low": -0.8, "missing": -1.0, "cold": -0.8,
}
INTENSIFIERS = {"very": 1.5, "really": 1.5, "extremely": 2.0,
                "absolutely": 2.0, "totally": 1.5, "so": 1.4,
                "quite": 1.2, "incredibly": 2.0, "highly": 1.5}
NEGATIONS = {"not", "no", "never", "n't", "cannot", "can't", "won't",
             "don't", "doesn't", "didn't", "isn't", "wasn't", "nope"}

WORD_RE = re.compile(r"[a-z]+(?:n't)?")


class SentimentError(ValueError):
    """Raised when a sentiment operation is invalid (bad input, missing id)."""


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def load_reviews() -> list[dict]:
    """Load all saved reviews; empty list when missing or corrupted."""
    if not os.path.exists(DATA_FILE):
        return []
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        print(f"Warning: {DATA_FILE} is corrupted; starting with an "
              "empty list.", file=sys.stderr)
        return []
    return data if isinstance(data, list) else []


def save_reviews(items: list[dict]) -> None:
    """Persist ``items`` to :data:`DATA_FILE` as indented JSON."""
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def next_id(items: list[dict]) -> int:
    """Return the next free review id."""
    return max((r["id"] for r in items), default=0) + 1


def find_review(items: list[dict], review_id: int) -> dict | None:
    """Return the review with ``review_id``, or ``None``."""
    for item in items:
        if item["id"] == review_id:
            return item
    return None


# ---------------------------------------------------------------------------
# Pure analysis (no I/O)
# ---------------------------------------------------------------------------

def require_text(text: str) -> str:
    """Strip ``text``; raise :class:`SentimentError` when blank."""
    text = (text or "").strip()
    if not text:
        raise SentimentError("Text is required.")
    return text


def classify(text: str) -> dict:
    """Classify ``text`` and return a result dict.

    Result keys: ``label`` (``positive`` / ``negative`` / ``neutral``),
    ``score`` (signed, roughly -1..1 after normalization),
    ``positive_words``, ``negative_words`` and ``explanation``.
    Intensifiers boost the following sentiment word; a negation in
    the previous two words flips its sign. Raises
    :class:`SentimentError` on blank text.
    """
    text = require_text(text)
    words = WORD_RE.findall(text.lower())
    total = 0.0
    pos_words: list[str] = []
    neg_words: list[str] = []
    for i, word in enumerate(words):
        weight = POSITIVE.get(word, NEGATIVE.get(word, 0.0))
        if weight == 0.0:
            continue
        window = words[max(0, i - 2):i]
        if any(w in NEGATIONS for w in window):
            weight = -weight
        if i > 0 and words[i - 1] in INTENSIFIERS:
            weight *= INTENSIFIERS[words[i - 1]]
        total += weight
        (pos_words if weight > 0 else neg_words).append(word)
    sentiment_words = len(pos_words) + len(neg_words)
    score = total / max(1, sentiment_words) / 2.0
    score = max(-1.0, min(1.0, score))
    if score >= 0.15:
        label = "positive"
    elif score <= -0.15:
        label = "negative"
    else:
        label = "neutral"
    if sentiment_words == 0:
        explanation = ("No sentiment words found — the text reads as "
                       "factual or neutral.")
    elif label == "positive":
        explanation = (f"{len(pos_words)} positive word(s) "
                       f"({', '.join(sorted(set(pos_words))[:5])}) "
                       f"outweigh {len(neg_words)} negative word(s).")
    elif label == "negative":
        explanation = (f"{len(neg_words)} negative word(s) "
                       f"({', '.join(sorted(set(neg_words))[:5])}) "
                       f"outweigh {len(pos_words)} positive word(s).")
    else:
        explanation = ("Positive and negative words roughly balance out, "
                       "so the text reads as neutral.")
    return {"label": label, "score": round(score, 3),
            "positive_words": sorted(set(pos_words)),
            "negative_words": sorted(set(neg_words)),
            "explanation": explanation}


def label_badge(label: str) -> str:
    """Return the CSS badge class for a sentiment ``label``."""
    return {"positive": "green", "negative": "red",
            "neutral": "gray"}.get(label, "gray")


def analyze_batch(texts: list[str]) -> dict:
    """Classify many texts; return per-item results plus a summary.

    Blank entries are skipped. Raises :class:`SentimentError` when
    every entry is blank.
    """
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        raise SentimentError("At least one non-empty text is required.")
    results = [{"text": t, **classify(t)} for t in cleaned]
    counts = {label: sum(1 for r in results if r["label"] == label)
              for label in ("positive", "negative", "neutral")}
    total = len(results)
    return {
        "results": results,
        "counts": counts,
        "total": total,
        "average_score": round(
            sum(r["score"] for r in results) / total, 3),
        "overall": max(counts, key=lambda k: counts[k]),
    }


# ---------------------------------------------------------------------------
# Service operations (stored reviews)
# ---------------------------------------------------------------------------

def add_review(text: str) -> dict:
    """Classify and store a review; return the stored review."""
    result = classify(text)
    items = load_reviews()
    review = {"id": next_id(items), "text": text.strip(),
              "created": date.today().isoformat(), **result}
    items.append(review)
    save_reviews(items)
    return review


def list_reviews() -> list[dict]:
    """Return all saved reviews, newest first."""
    return sorted(load_reviews(), key=lambda r: r["id"], reverse=True)


def delete_review(review_id: int) -> dict:
    """Delete a review and return it; raises when missing."""
    items = load_reviews()
    item = find_review(items, review_id)
    if item is None:
        raise SentimentError(f"No review with id {review_id}.")
    items.remove(item)
    save_reviews(items)
    return item


def review_stats() -> dict[str, int | float]:
    """Return ``{"total", "positive", "negative", "neutral",
    "average_score"}`` over saved reviews."""
    items = load_reviews()
    stats: dict[str, int | float] = {
        "total": len(items),
        "positive": sum(1 for r in items if r["label"] == "positive"),
        "negative": sum(1 for r in items if r["label"] == "negative"),
        "neutral": sum(1 for r in items if r["label"] == "neutral"),
        "average_score": 0.0,
    }
    if items:
        stats["average_score"] = round(
            sum(r["score"] for r in items) / len(items), 3)
    return stats


# ---------------------------------------------------------------------------
# Command-line wrappers
# ---------------------------------------------------------------------------

def cmd_classify(args: argparse.Namespace) -> int:
    """Classify one text from the CLI (no save)."""
    try:
        result = classify(args.text)
    except SentimentError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Sentiment: {result['label']} (score {result['score']})")
    print(result["explanation"])
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    """Classify and save a review from the CLI."""
    try:
        review = add_review(args.text)
    except SentimentError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved review [{review['id']}]: {review['label']} "
          f"(score {review['score']}).")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    """Classify every line of a file from the CLI."""
    try:
        with open(args.file, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        batch = analyze_batch(lines)
    except (SentimentError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    for r in batch["results"]:
        print(f"[{r['label']}] ({r['score']}) {r['text']}")
    print(f"Summary: {batch['counts']} — overall {batch['overall']}, "
          f"average score {batch['average_score']}.")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    """List saved reviews from the CLI."""
    items = list_reviews()
    if not items:
        print("No reviews saved yet.")
        return 0
    for r in items:
        print(f"[{r['id']}] {r['label']} ({r['score']}): {r['text'][:80]}")
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    """Delete a saved review from the CLI."""
    try:
        item = delete_review(args.id)
    except SentimentError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Deleted review [{item['id']}].")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="sentiment.py",
        description="Sentiment Analysis Tool — classify text reviews as "
                    "positive, negative or neutral.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cls = sub.add_parser("classify", help="Classify one text (no save).")
    p_cls.add_argument("text", help="Text to classify.")
    p_cls.set_defaults(func=cmd_classify)

    p_add = sub.add_parser("add", help="Classify and save a review.")
    p_add.add_argument("text", help="Review text.")
    p_add.set_defaults(func=cmd_add)

    p_batch = sub.add_parser("batch", help="Classify every line of a file.")
    p_batch.add_argument("file", help="Text file, one review per line.")
    p_batch.set_defaults(func=cmd_batch)

    p_list = sub.add_parser("list", help="List saved reviews.")
    p_list.set_defaults(func=cmd_list)

    p_del = sub.add_parser("delete", help="Delete a saved review.")
    p_del.add_argument("id", type=int, help="Review id.")
    p_del.set_defaults(func=cmd_delete)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the command-line app."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
