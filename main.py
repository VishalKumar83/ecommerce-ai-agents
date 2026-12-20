"""Run the AI agent crew for one product (or every product in the catalog).

Examples:
    python main.py                      # product P1001, sequential
    python main.py --product P1003
    python main.py --all                # every product, one output folder each
    python main.py --process hierarchical
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# CrewAI prints emoji logs; make the Windows console accept them.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
load_dotenv(ROOT / ".env")


def run_for(product_id: str, process: str) -> None:
    out_dir = ROOT / "outputs" / product_id
    out_dir.mkdir(parents=True, exist_ok=True)
    from ecom_crew.crew import EcommerceCrew

    print(f"\n=== Running AI agent crew for {product_id} ({process}) ===\n")
    result = EcommerceCrew(process=process, output_dir=str(out_dir)).crew().kickoff(
        inputs={"product_id": product_id}
    )
    print(f"\nDone. Reports saved in {out_dir}")
    if getattr(result, "token_usage", None):
        print(f"Token usage: {result.token_usage}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-agent powered e-commerce crew")
    parser.add_argument("--product", default="P1001", help="Product id from data/products.json")
    parser.add_argument("--all", action="store_true", help="Run for every product")
    parser.add_argument("--process", choices=["sequential", "hierarchical"], default="sequential")
    args = parser.parse_args()

    from ecom_crew.tools.store_data import get_products

    ids = [p["id"] for p in get_products()] if args.all else [args.product]
    for pid in ids:
        run_for(pid, args.process)


if __name__ == "__main__":
    main()
