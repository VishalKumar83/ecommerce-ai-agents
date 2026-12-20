"""Tests for the tool logic. These run without any LLM or API key."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ["ECOM_DATA_DIR"] = str(ROOT / "data")  # fixed sample data, no download
sys.path.insert(0, str(ROOT / "src"))

from ecom_crew.tools import store_data  # noqa: E402


def test_products_load():
    ids = [p["id"] for p in store_data.get_products()]
    assert ids == ["P1001", "P1002", "P1003"]


def test_unknown_product_raises():
    with pytest.raises(KeyError):
        store_data.get_product("NOPE")


def test_review_analysis():
    r = store_data.analyze_reviews("P1001")
    assert r["review_count"] == 6
    assert r["average_rating"] == 3.33
    assert r["rating_distribution"]["5"] == 2
    assert all(-1 <= x["sentiment"] <= 1 for x in r["reviews"])


def test_price_comparison_ignores_out_of_stock():
    p = store_data.compare_prices("P1001")
    # QuickBuy (2399) is out of stock, so lowest in-stock is ShopKart 2299
    assert p["lowest_in_stock"] == {"competitor": "ShopKart", "price": 2299}
    assert p["out_of_stock_competitors"] == ["QuickBuy"]
    assert p["market_position"] == "mid-market"


def test_cheapest_position():
    p = store_data.compare_prices("P1002")
    assert p["market_position"] == "cheapest"
    assert p["gap_vs_average_pct"] < 0
