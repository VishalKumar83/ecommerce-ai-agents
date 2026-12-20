"""CrewAI tool wrappers around store_data. Each agent only gets the tools it needs."""
from __future__ import annotations

import json

from crewai.tools import tool

from . import store_data


def _dump(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


@tool("Product Catalog Lookup")
def product_catalog_tool(product_id: str) -> str:
    """Return the catalog entry (name, price, features, audience, current description)
    for a product id such as 'P1001'. Pass 'all' to list every product."""
    if product_id.strip().lower() == "all":
        return _dump(store_data.get_products())
    try:
        return _dump(store_data.get_product(product_id))
    except KeyError as e:
        return str(e)


@tool("Customer Review Analyzer")
def review_analyzer_tool(product_id: str) -> str:
    """Analyze all customer reviews for a product id: average rating, rating
    distribution, sentiment per review, top keywords and the raw review text."""
    try:
        return _dump(store_data.analyze_reviews(product_id))
    except KeyError as e:
        return str(e)


@tool("Competitor Price Tracker")
def competitor_price_tool(product_id: str) -> str:
    """Compare our price for a product id against competitor prices: average,
    lowest in-stock offer, % gap, market position and stock status."""
    try:
        return _dump(store_data.compare_prices(product_id))
    except KeyError as e:
        return str(e)
