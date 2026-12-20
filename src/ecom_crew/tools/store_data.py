"""Pure-Python data access + analytics for the store.

Kept separate from CrewAI so it can be unit-tested without an LLM, and so the
JSON files can later be swapped for a real database, Shopify API or a scraper.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from statistics import mean

DATA_DIR = Path(os.getenv("ECOM_DATA_DIR", Path(__file__).resolve().parents[3] / "data"))

POSITIVE = {
    "amazing", "great", "excellent", "love", "perfect", "best", "smart", "comfortable",
    "handy", "premium", "solid", "easy", "beautiful", "good", "value", "changer", "hot",
}
NEGATIVE = {
    "disconnects", "annoying", "slow", "cheap", "loose", "falls", "stopped", "disappointed",
    "poor", "rattles", "came", "lag", "broken", "bad", "wish",
}
STOPWORDS = {
    "the", "a", "an", "is", "it", "and", "for", "of", "to", "in", "on", "my", "with", "but",
    "at", "no", "all", "very", "this", "that", "be", "was", "are", "i", "after", "while",
    "fine", "though", "bit", "little", "sometimes", "easily", "whole", "week", "lasts",
}


def _load(name: str) -> list[dict]:
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def get_products() -> list[dict]:
    return _load("products.json")


def get_product(product_id: str) -> dict:
    for p in get_products():
        if p["id"].lower() == product_id.strip().lower():
            return p
    raise KeyError(f"Unknown product id: {product_id}")


def _sentiment(text: str) -> float:
    words = re.findall(r"[a-z]+", text.lower())
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


def analyze_reviews(product_id: str) -> dict:
    """Rating stats, keyword sentiment, and the raw reviews for one product."""
    product = get_product(product_id)
    reviews = [r for r in _load("reviews.json") if r["product_id"] == product["id"]]
    if not reviews:
        return {"product_id": product["id"], "review_count": 0}

    ratings = [r["rating"] for r in reviews]
    scored = [{**r, "sentiment": round(_sentiment(r["text"]), 2)} for r in reviews]
    words = Counter(
        w for r in reviews for w in re.findall(r"[a-z]+", r["text"].lower())
        if w not in STOPWORDS and len(w) > 3
    )
    return {
        "product_id": product["id"],
        "product_name": product["name"],
        "review_count": len(reviews),
        "average_rating": round(mean(ratings), 2),
        "rating_distribution": {str(s): ratings.count(s) for s in range(5, 0, -1)},
        "positive_share": round(sum(r >= 4 for r in ratings) / len(ratings), 2),
        "negative_share": round(sum(r <= 2 for r in ratings) / len(ratings), 2),
        "top_keywords": [w for w, _ in words.most_common(10)],
        "reviews": scored,
    }


def compare_prices(product_id: str) -> dict:
    """Where our price sits against competitors, plus a rule-based suggestion."""
    product = get_product(product_id)
    rows = [c for c in _load("competitor_prices.json") if c["product_id"] == product["id"]]
    ours = product["our_price"]
    in_stock = [c for c in rows if c["in_stock"]] or rows
    prices = [c["price"] for c in in_stock]
    lowest = min(in_stock, key=lambda c: c["price"])
    avg = mean(prices)
    gap_pct = round((ours - avg) / avg * 100, 1)

    if ours > max(prices):
        position = "most expensive"
    elif ours <= min(prices):
        position = "cheapest"
    else:
        position = "mid-market"

    if gap_pct > 5:
        suggestion = f"Consider lowering towards {round(avg)} or justify the premium with stronger value messaging."
    elif gap_pct < -5:
        suggestion = "Price advantage: lead campaigns with it, or test a small increase to improve margin."
    else:
        suggestion = "Price is competitive; compete on bundles, delivery speed and reviews."

    return {
        "product_id": product["id"],
        "product_name": product["name"],
        "currency": product["currency"],
        "our_price": ours,
        "competitor_average_in_stock": round(avg),
        "lowest_in_stock": {"competitor": lowest["competitor"], "price": lowest["price"]},
        "gap_vs_average_pct": gap_pct,
        "market_position": position,
        "out_of_stock_competitors": [c["competitor"] for c in rows if not c["in_stock"]],
        "rule_based_suggestion": suggestion,
        "competitors": rows,
    }
