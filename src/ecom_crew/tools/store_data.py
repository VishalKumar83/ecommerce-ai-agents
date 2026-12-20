"""Pure-Python data access + analytics for the store.

Kept separate from CrewAI so it can be unit-tested without an LLM. The numbers the
agents use (averages, shares, price gaps) are computed here, never guessed by the LLM.

Data source (in order):
  1. ECOM_DATA_DIR, if set (tests use the sample data this way)
  2. ECOM_DATASET=sample  -> the small hand-made sample in data/
  3. default              -> real Flipkart reviews, built by real_data.py on first use;
                             falls back to the sample if the download fails.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
SAMPLE_DIR = ROOT / "data"
LLM_REVIEW_SAMPLE = 30  # reviews shown to the LLM; stats always use every review

POSITIVE = {
    "amazing", "great", "excellent", "love", "perfect", "best", "smart", "comfortable",
    "handy", "premium", "solid", "easy", "beautiful", "good", "value", "changer", "hot",
    "awesome", "super", "superb", "nice", "fantastic", "wonderful", "worth",
}
NEGATIVE = {
    "disconnects", "annoying", "slow", "cheap", "loose", "falls", "stopped", "disappointed",
    "poor", "rattles", "lag", "broken", "bad", "worst", "waste", "defective", "damaged",
    "faulty", "noise", "noisy", "useless", "return", "issue", "problem",
}
STOPWORDS = {
    "the", "a", "an", "is", "it", "and", "for", "of", "to", "in", "on", "my", "with", "but",
    "at", "no", "all", "very", "this", "that", "be", "was", "are", "i", "after", "while",
    "fine", "though", "bit", "little", "sometimes", "easily", "whole", "week", "lasts",
    "product", "its", "not", "have", "has", "also", "so", "you", "your", "just", "than",
    "from", "they", "them", "can", "will", "would", "get", "got", "one", "really", "much",
    "more", "only", "like", "dont", "does", "did", "use", "using", "used", "price", "buy",
    "flipkart", "item", "money", "time", "days", "months", "month", "quality", "good",
    "nice", "best", "great", "awesome", "super", "excellent", "worth", "amazing", "what",
    "when", "there", "which", "about", "then", "even", "other", "after", "before", "some",
    "because", "been", "were", "could", "should", "this", "these", "those", "into",
}


@lru_cache(maxsize=1)
def data_dir() -> Path:
    if os.getenv("ECOM_DATA_DIR"):
        return Path(os.environ["ECOM_DATA_DIR"])
    if os.getenv("ECOM_DATASET", "flipkart").lower() == "sample":
        return SAMPLE_DIR
    try:
        from .real_data import ensure_real_data

        return ensure_real_data()
    except Exception as exc:  # offline or dataset unavailable
        print(f"[store_data] Real data unavailable ({exc}); using sample data.")
        return SAMPLE_DIR


def dataset_name() -> str:
    return "sample" if data_dir() == SAMPLE_DIR else "flipkart"


@lru_cache(maxsize=8)
def _load_cached(folder: str, name: str) -> tuple:
    with open(Path(folder) / name, encoding="utf-8") as f:
        return tuple(json.load(f))


def _load(name: str) -> list[dict]:
    return [dict(r) for r in _load_cached(str(data_dir()), name)]


def get_products() -> list[dict]:
    return _load("products.json")


def get_product(product_id: str) -> dict:
    for p in get_products():
        if p["id"].lower() == product_id.strip().lower():
            return p
    raise KeyError(f"Unknown product id: {product_id}")


def _keyword_sentiment(text: str) -> float:
    words = re.findall(r"[a-z]+", text.lower())
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


def _sentiment(review: dict) -> float:
    """Use the dataset's human/model label when present, else a keyword score."""
    label = review.get("label")
    if label in ("positive", "neutral", "negative"):
        return {"positive": 1.0, "neutral": 0.0, "negative": -1.0}[label]
    return round(_keyword_sentiment(review["text"]), 2)


def _keywords(reviews: list[dict], n: int = 8) -> list[str]:
    words = Counter(
        w for r in reviews for w in set(re.findall(r"[a-z]+", r["text"].lower()))
        if w not in STOPWORDS and len(w) > 3
    )
    return [w for w, _ in words.most_common(n)]


def _llm_sample(reviews: list[dict], k: int = LLM_REVIEW_SAMPLE) -> list[dict]:
    """A balanced, informative sample: complaints matter as much as praise.

    Takes the longest (most detailed) reviews from each rating band, roughly
    40% positive, 20% mixed and 40% negative, so the agents see real problems.
    """
    if len(reviews) <= k:
        return reviews
    bands = {
        "pos": [r for r in reviews if r["rating"] >= 4],
        "mid": [r for r in reviews if r["rating"] == 3],
        "neg": [r for r in reviews if r["rating"] <= 2],
    }
    quota = {"pos": int(k * 0.4), "mid": int(k * 0.2), "neg": k - int(k * 0.4) - int(k * 0.2)}
    picked: list[dict] = []
    for band, rows in bands.items():
        rows = sorted(rows, key=lambda r: -min(len(r["text"]), 400))
        picked += rows[: quota[band]]
    # Fill any gap (e.g. few negative reviews) with the next most detailed ones.
    rest = sorted((r for r in reviews if r not in picked), key=lambda r: -min(len(r["text"]), 400))
    return picked + rest[: k - len(picked)]


def analyze_reviews(product_id: str, include_all: bool = False) -> dict:
    """Rating stats over every review, plus a balanced sample of review text for the LLM."""
    product = get_product(product_id)
    reviews = [r for r in _load("reviews.json") if r["product_id"] == product["id"]]
    if not reviews:
        return {"product_id": product["id"], "review_count": 0}

    ratings = [r["rating"] for r in reviews]
    scored = [{**r, "sentiment": _sentiment(r)} for r in reviews]
    shown = scored if include_all else _llm_sample(scored)
    praise = _keywords([r for r in reviews if r["rating"] >= 4])
    negative = [r for r in reviews if r["rating"] <= 2]
    return {
        "product_id": product["id"],
        "product_name": product["name"],
        "data_source": product.get("source", "sample data"),
        "review_count": len(reviews),
        "average_rating": round(mean(ratings), 2),
        "rating_distribution": {str(s): ratings.count(s) for s in range(5, 0, -1)},
        "positive_share": round(sum(r >= 4 for r in ratings) / len(ratings), 2),
        "negative_share": round(sum(r <= 2 for r in ratings) / len(ratings), 2),
        "top_keywords": _keywords(reviews, 10),
        "praise_keywords": praise,
        "complaint_keywords": [w for w in _keywords(negative, 20) if w not in praise][:8],
        "reviews_shown": len(shown),
        "reviews": shown,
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
