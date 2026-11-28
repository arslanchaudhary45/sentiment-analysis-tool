"""Unit tests for the Sentiment Analysis service layer (sentiment.py).

Run from the project folder with:

    pip install -r requirements-dev.txt
    pytest
"""

from __future__ import annotations

import pytest

import sentiment


@pytest.fixture(autouse=True)
def isolated_data_file(tmp_path, monkeypatch):
    """Point the service at a fresh temporary data file per test."""
    monkeypatch.setattr(sentiment, "DATA_FILE",
                        str(tmp_path / "reviews.json"))


def test_classify_positive():
    """A glowing review is positive with a positive score."""
    result = sentiment.classify(
        "I loved this product — amazing quality, fantastic support!")
    assert result["label"] == "positive"
    assert result["score"] > 0
    assert "loved" in result["positive_words"]


def test_classify_negative():
    """A furious review is negative with a negative score."""
    result = sentiment.classify(
        "Terrible service, awful food, I hated everything about it.")
    assert result["label"] == "negative"
    assert result["score"] < 0


def test_classify_neutral():
    """A factual sentence with no sentiment words is neutral."""
    result = sentiment.classify("The package arrived on Tuesday.")
    assert result["label"] == "neutral"
    assert result["score"] == 0.0


def test_negation_flips_sentiment():
    """'Not good' reads as negative, not positive."""
    result = sentiment.classify("The food was not good at all.")
    assert result["label"] == "negative"


def test_intensifier_boosts_score():
    """'Very good' scores higher than plain 'good'."""
    plain = sentiment.classify("The hotel was good.")
    strong = sentiment.classify("The hotel was very good.")
    assert strong["score"] > plain["score"]


def test_classify_rejects_blank():
    """Blank text is refused."""
    with pytest.raises(sentiment.SentimentError, match="Text is required"):
        sentiment.classify("   ")


def test_analyze_batch_summary():
    """Batch results count labels and pick the overall sentiment."""
    batch = sentiment.analyze_batch([
        "I loved it!", "Amazing experience.", "Terrible, never again."])
    assert batch["total"] == 3
    assert batch["counts"]["positive"] == 2
    assert batch["counts"]["negative"] == 1
    assert batch["overall"] == "positive"


def test_analyze_batch_rejects_all_blank():
    """An all-blank batch is refused."""
    with pytest.raises(sentiment.SentimentError, match="non-empty"):
        sentiment.analyze_batch(["  ", ""])


def test_add_and_list_reviews():
    """Adding stores the classification."""
    review = sentiment.add_review("I loved it!")
    assert review["id"] == 1
    assert review["label"] == "positive"
    assert len(sentiment.list_reviews()) == 1


def test_delete_review():
    """Deleting removes the review."""
    sentiment.add_review("I loved it!")
    deleted = sentiment.delete_review(1)
    assert deleted["label"] == "positive"
    assert sentiment.list_reviews() == []


def test_delete_missing_review():
    """Deleting a missing id raises a clear error."""
    with pytest.raises(sentiment.SentimentError,
                       match="No review with id 9"):
        sentiment.delete_review(9)


def test_review_stats():
    """Stats count labels and average the score."""
    sentiment.add_review("I loved it!")
    sentiment.add_review("Terrible, never again.")
    stats = sentiment.review_stats()
    assert stats["total"] == 2
    assert stats["positive"] == 1
    assert stats["negative"] == 1


def test_corrupt_data_file_falls_back_empty():
    """A corrupted reviews.json loads as an empty list."""
    with open(sentiment.DATA_FILE, "w", encoding="utf-8") as f:
        f.write("broken")
    assert sentiment.load_reviews() == []
