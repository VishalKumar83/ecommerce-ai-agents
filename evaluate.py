"""Evaluate: does the 4-agent crew beat a single prompt on the same data and model?

    python evaluate.py                    # all products
    python evaluate.py --products P1001 P1003
    python evaluate.py --rerun            # regenerate outputs even if they exist
    python evaluate.py --judge-model gemini/gemini-3.8-flash

Writes eval/results.json and eval/RESULTS.md, and copies the crew's reports into
demo_outputs/ so the deployed dashboard can show them instantly.
Free-tier note: one product costs roughly 15-30 crew requests + 1 baseline + 2 judge calls.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
load_dotenv(ROOT / ".env")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")  # skip CrewAI's interactive "View trace?" prompt

from ecom_crew import evaluation as ev  # noqa: E402
from ecom_crew.crew import DEFAULT_MODEL  # noqa: E402
from ecom_crew.runner import load_reports, run_crew  # noqa: E402
from ecom_crew.tools import store_data  # noqa: E402

EVAL_DIR = ROOT / "eval"


def with_retry(fn, *args, tries: int = 4, **kwargs):
    """Free tiers return 429 when busy: wait and try again."""
    for attempt in range(tries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            text = str(exc).lower()
            if attempt == tries - 1 or not any(k in text for k in ("429", "quota", "rate", "503", "overloaded")):
                raise
            wait = 30 * (attempt + 1)
            print(f"   rate limited, waiting {wait}s ...")
            time.sleep(wait)


def evaluate_product(pid: str, model: str, judge_model: str, key: str | None, rerun: bool) -> dict:
    crew_dir, base_dir = ROOT / "outputs" / pid, ROOT / "outputs" / pid / "baseline"
    name = store_data.get_product(pid)["name"]
    print(f"\n=== {pid}: {name[:70]}")

    if rerun or load_reports(crew_dir, pid) is None:
        print("   running the 4-agent crew ...")
        with_retry(run_crew, pid, crew_dir, model=model, api_key=key)
    crew_meta = json.loads((crew_dir / "meta.json").read_text(encoding="utf-8"))

    if rerun or not (base_dir / "meta.json").exists():
        print("   running the single-prompt baseline ...")
        with_retry(ev.run_baseline, pid, model, key, base_dir)
    base_meta = json.loads((base_dir / "meta.json").read_text(encoding="utf-8"))

    crew_out, base_out = ev.load_outputs(crew_dir), ev.load_outputs(base_dir)
    print("   automatic checks + blind judge (2 orderings) ...")
    verdict = with_retry(ev.judge, crew_out, base_out, pid, judge_model, key)
    return {
        "product_id": pid,
        "product_name": name,
        "crew": {"meta": crew_meta, "auto": ev.auto_checks(crew_out, pid)},
        "baseline": {"meta": base_meta, "auto": ev.auto_checks(base_out, pid)},
        "judge": verdict,
    }


def write_markdown(results: dict) -> str:
    s = results["summary"]
    lines = [
        "# Evaluation: 4-agent crew vs single prompt",
        "",
        f"Generated {results['generated_at']} · model `{results['model']}` · judge `{results['judge_model']}` · "
        f"data: {results['dataset']} · {len(results['products'])} products × 4 deliverables",
        "",
        "## Summary",
        "",
        "| | Multi-agent crew | Single prompt |",
        "|---|---|---|",
        f"| Blind judge wins (both orderings agree) | {s['wins']['crew']} | {s['wins']['baseline']} |",
        f"| Judge score (1–10, avg of 4 criteria) | {s['judge_overall']['crew']} | {s['judge_overall']['baseline']} |",
        f"| Automatic checks (0–1) | {s['auto_overall']['crew']} | {s['auto_overall']['baseline']} |",
        f"| Avg tokens per product | {s['avg_tokens']['crew']:,} | {s['avg_tokens']['baseline']:,} |",
        "",
        f"Ties (judges disagreed or called it even): {s['wins']['tie']}.",
        "",
        "## Judge scores by criterion",
        "",
        "| Criterion | Crew | Single prompt |",
        "|---|---|---|",
    ]
    for c in ev.CRITERIA:
        lines.append(f"| {c} | {s['judge_scores']['crew'][c]} | {s['judge_scores']['baseline'][c]} |")
    lines += ["", "## Per product", "", "| Product | Deliverable | Winner | Crew auto | Single auto |", "|---|---|---|---|---|"]
    for p in results["products"]:
        for key, title, _ in ev.DELIVERABLES:
            lines.append(f"| {p['product_name'][:40]} | {title} | {p['judge'][key]['winner']} | "
                         f"{p['crew']['auto']['overall']} | {p['baseline']['auto']['overall']} |")
    lines += [
        "",
        "## Method",
        "",
        "Both systems get the same tool data and the same model. The judge sees the two outputs as A and B, "
        "is given the ground-truth facts, and scores each deliverable twice with A/B swapped; a win counts "
        "only when both orderings agree. Automatic checks need no LLM: quote grounding (are quoted customer "
        "words really in the reviews?), price accuracy, SEO format limits, campaign completeness and whether "
        "real complaints are addressed.",
        "",
        "**Limitations:** small sample; the judge is an LLM from the same family as the generator; "
        "results vary between runs.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--products", nargs="*", help="Product ids (default: all)")
    parser.add_argument("--model", default=os.getenv("MODEL", DEFAULT_MODEL))
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", os.getenv("MODEL", DEFAULT_MODEL)))
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--no-demo-copy", action="store_true")
    parser.add_argument("--merge", action="store_true",
                        help="Keep other products from the existing eval/results.json")
    args = parser.parse_args()

    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if args.model.startswith("gemini/") and not key:
        sys.exit("Set GEMINI_API_KEY in .env first (free key: https://aistudio.google.com/apikey).")

    ids = args.products or [p["id"] for p in store_data.get_products()]
    products = []
    for pid in ids:
        try:
            products.append(evaluate_product(pid, args.model, args.judge_model, key, args.rerun))
        except Exception as exc:
            print(f"   skipped {pid}: {str(exc)[:200]}")
    if not products:
        sys.exit("No product could be evaluated.")
    if args.merge and (EVAL_DIR / "results.json").exists():
        done = {p["product_id"] for p in products}
        old = json.loads((EVAL_DIR / "results.json").read_text(encoding="utf-8"))["products"]
        for p in old:
            if p["product_id"] not in done:  # re-score the automatic checks with the current code
                pid = p["product_id"]
                p["crew"]["auto"] = ev.auto_checks(ev.load_outputs(ROOT / "outputs" / pid), pid)
                p["baseline"]["auto"] = ev.auto_checks(ev.load_outputs(ROOT / "outputs" / pid / "baseline"), pid)
                products.append(p)
        products.sort(key=lambda p: p["product_id"])

    results = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "model": args.model,
        "judge_model": args.judge_model,
        "dataset": store_data.dataset_name(),
        "products": products,
        "summary": ev.summarise(products),
    }
    EVAL_DIR.mkdir(exist_ok=True)
    (EVAL_DIR / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (EVAL_DIR / "RESULTS.md").write_text(write_markdown(results), encoding="utf-8")

    if not args.no_demo_copy:
        for p in products:
            if not (ROOT / "outputs" / p["product_id"] / "meta.json").exists():
                continue
            src, dst = ROOT / "outputs" / p["product_id"], ROOT / "demo_outputs" / p["product_id"]
            dst.mkdir(parents=True, exist_ok=True)
            for f in [*(f for _, _, f in ev.DELIVERABLES), "meta.json"]:
                shutil.copy2(src / f, dst / f)
            shutil.copytree(src / "baseline", dst / "baseline", dirs_exist_ok=True)

    s = results["summary"]
    print(f"\nCrew wins {s['wins']['crew']}, single prompt wins {s['wins']['baseline']}, ties {s['wins']['tie']}")
    print(f"Judge score: crew {s['judge_overall']['crew']} vs single {s['judge_overall']['baseline']}")
    print(f"Auto checks: crew {s['auto_overall']['crew']} vs single {s['auto_overall']['baseline']}")
    print("Saved eval/results.json and eval/RESULTS.md")


if __name__ == "__main__":
    main()
