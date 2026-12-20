"""Build the store's data files from real Flipkart reviews.

Source: the public Hugging Face dataset `ml-hub/flipkart-reviews` (product name,
listed price, star rating, review text and a sentiment label). The dataset has no
licence listed, so the review text is downloaded at run time and never committed.

`data/flipkart_catalog.json` decides which products we "sell" and which real
products compete with them. Output files use the same schema as the sample data:
products.json, reviews.json and competitor_prices.json.
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CATALOG = ROOT / "data" / "flipkart_catalog.json"
RAW_FILE = ROOT / "data" / "raw" / "flipkart_train.parquet"
REAL_DIR = ROOT / "data" / "real"
DATASET_URL = (
    "https://huggingface.co/api/datasets/ml-hub/flipkart-reviews/parquet/default/train/0.parquet"
)
SOURCE = "Flipkart reviews (Hugging Face: ml-hub/flipkart-reviews)"


def clean_name(name: str) -> str:
    """The dataset turned some characters into '?'. Tidy the product names."""
    name = re.sub(r"\?{2,}", " ", name).replace("Lakm??", "Lakme")
    return re.sub(r"\s+", " ", name).strip()


def clean_text(text: str) -> str:
    text = re.sub(r"read more$", "", str(text).strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def features_from_name(name: str) -> list[str]:
    """Use the specs Flipkart puts in the product name: 'X (1.5 L, Silver)' -> parts."""
    inside = re.findall(r"\(([^)]*)\)", name)
    parts = [p.strip() for chunk in inside for p in chunk.split(",") if p.strip()]
    head = re.sub(r"\([^)]*\)", "", name).strip()
    return [head] + parts


def download(dest: Path = RAW_FILE, url: str = DATASET_URL) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)  # ~1.1 MB
    return dest


def _match(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    rows = df[df["name"].str.startswith(prefix)]
    if rows.empty:
        raise ValueError(f"No product in the dataset starts with {prefix!r}")
    # Several listings can share a prefix (e.g. colours): keep the most-reviewed one.
    best = rows["name"].value_counts().idxmax()
    return rows[rows["name"] == best]


def build(df: pd.DataFrame, catalog: dict) -> dict[str, list[dict]]:
    """Turn the raw review table into products / reviews / competitor_prices."""
    df = df.dropna(subset=["product_name", "product_price", "Rate"]).copy()  # some rows lack a rating
    df["name"] = df["product_name"].map(clean_name)
    products, reviews, competitors = [], [], []

    for item in catalog["products"]:
        ours = _match(df, item["match"])
        name = ours["name"].iloc[0]
        products.append(
            {
                "id": item["id"],
                "name": name,
                "category": item["category"],
                "our_price": int(ours["product_price"].iloc[0]),
                "currency": "INR",
                "features": features_from_name(name),
                "target_audience": item["target_audience"],
                "current_description": "",
                "source": SOURCE,
            }
        )
        for r in ours.itertuples():
            text = clean_text(r.text) or clean_text(r.Review)
            if not text:
                continue
            reviews.append(
                {
                    "product_id": item["id"],
                    "rating": int(r.Rate),
                    "title": clean_text(r.Review),
                    "text": text,
                    "label": r.labels,
                }
            )
        for prefix in item["competitors"]:
            comp = _match(df, prefix)
            competitors.append(
                {
                    "product_id": item["id"],
                    "competitor": comp["name"].iloc[0],
                    "price": int(comp["product_price"].iloc[0]),
                    "in_stock": True,  # the dataset has no stock information
                    "rating": round(float(comp["Rate"].mean()), 2),
                    "review_count": int(len(comp)),
                }
            )
    return {"products": products, "reviews": reviews, "competitor_prices": competitors}


def ensure_real_data(out_dir: Path = REAL_DIR) -> Path:
    """Download (once) and build the real dataset. Returns the folder with the JSON files."""
    if all((out_dir / f).exists() for f in ("products.json", "reviews.json", "competitor_prices.json")):
        return out_dir
    df = pd.read_parquet(download())
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    data = build(df, catalog)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, rows in data.items():
        (out_dir / f"{key}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return out_dir


if __name__ == "__main__":
    folder = ensure_real_data()
    print(f"Real data ready in {folder}")
