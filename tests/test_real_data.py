"""Tests for the real-data builder and the review sampling, on a tiny fake dataset."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecom_crew.tools import real_data, store_data  # noqa: E402


def fake_dataset() -> pd.DataFrame:
    rows = []
    for i in range(10):
        rows.append(("boAt Rockerz 510??????(Orange, On the Ear)", 1199.0, 5.0 if i < 7 else 1.0,
                     "super!", f"great bass and battery {i} READ MORE", "positive" if i < 7 else "negative"))
    rows += [("OnePlus Bullets Z2??????(Red)", 1999.0, 4.0, "nice", "good", "positive")] * 3
    rows += [("Aroma NB119??????(Green)", 499.0, 3.0, "ok", "average", "neutral")] * 2
    return pd.DataFrame(rows, columns=["product_name", "product_price", "Rate", "Review", "text", "labels"])


CATALOG = {"products": [{
    "id": "P1", "match": "boAt Rockerz", "category": "Headphones", "target_audience": "students",
    "competitors": ["OnePlus Bullets", "Aroma NB119"],
}]}


def test_clean_name_and_features():
    name = real_data.clean_name("Pigeon Kettle??????(1.5 L, Silver)")
    assert name == "Pigeon Kettle (1.5 L, Silver)"
    assert real_data.features_from_name(name) == ["Pigeon Kettle", "1.5 L", "Silver"]


def test_build_uses_real_prices_and_reviews():
    data = real_data.build(fake_dataset(), CATALOG)
    product = data["products"][0]
    assert product["our_price"] == 1199 and product["id"] == "P1"
    assert len(data["reviews"]) == 10
    assert not any("READ MORE" in r["text"] for r in data["reviews"])
    comps = {c["competitor"]: c for c in data["competitor_prices"]}
    assert comps["OnePlus Bullets Z2 (Red)"]["price"] == 1999
    assert comps["Aroma NB119 (Green)"]["rating"] == 3.0


def test_llm_sample_is_balanced():
    reviews = [{"rating": 5, "text": "x" * i} for i in range(100)] + \
              [{"rating": 1, "text": "bad " * i} for i in range(20)]
    sample = store_data._llm_sample(reviews, k=30)
    assert len(sample) == 30
    assert sum(r["rating"] <= 2 for r in sample) >= 12  # complaints are not drowned out
