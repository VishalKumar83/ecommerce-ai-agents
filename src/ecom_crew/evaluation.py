"""Does the multi-agent crew beat a single prompt? Measure it.

For each product, two systems get the SAME data and the SAME model:
  * crew      - the 4 CrewAI agents (outputs/<id>/)
  * baseline  - one LLM call with all the tool data and all 4 briefs in one prompt

They are compared two ways:
  1. Automatic checks (no LLM, fully reproducible):
     - quote grounding: are "quoted" customer words really in the reviews? (hallucination check)
     - price accuracy: does the pricing report state our and the competitors' real prices?
     - SEO format: title <= 60 chars, meta description <= 155 chars, >= 4 FAQ questions
     - campaign completeness: budget, KPIs, the 4 channels and a calendar are present
     - insight carry-over: do the SEO page and campaign address the real top complaints?
  2. A blind LLM judge: sees both outputs as "A" and "B" in random order, scores each
     deliverable on 4 criteria, then judges again with A/B swapped to cancel position
     bias. A system only "wins" a deliverable when both orderings agree.
"""
from __future__ import annotations

import json
import random
import re
from datetime import datetime
from pathlib import Path

from .crew import TASK_LABELS, build_llm
from .tools import store_data

DELIVERABLES = [
    ("review", "Review insights report", "1_review_insights.md"),
    ("pricing", "Pricing strategy report", "2_pricing_strategy.md"),
    ("seo", "SEO product page", "3_seo_product_page.md"),
    ("campaign", "Lead-generation marketing campaign", "4_marketing_campaign.md"),
]
CRITERIA = {
    "grounding": "Uses the real data: correct numbers, real customer quotes, nothing invented",
    "specificity": "Specific and actionable for THIS product, not generic advice",
    "completeness": "Covers everything the brief asked for",
    "coherence": "Consistent with the other deliverables (e.g. campaign uses the pricing and review findings)",
}


# ------------------------------------------------------------------ baseline
def _briefs() -> str:
    import yaml  # ships with crewai

    tasks = yaml.safe_load((Path(__file__).parent / "config" / "tasks.yaml").read_text(encoding="utf-8"))
    out = []
    for (key, title, _), task_key in zip(DELIVERABLES, TASK_LABELS):
        brief = " ".join(tasks[task_key]["description"].split())
        out.append(f"### {title}\n{brief}\nExpected: {' '.join(tasks[task_key]['expected_output'].split())}")
    return "\n\n".join(out)


def tool_data(product_id: str) -> dict:
    """Exactly what the crew's tools return, so both systems see the same facts."""
    return {
        "catalog": store_data.get_product(product_id),
        "reviews": store_data.analyze_reviews(product_id),
        "prices": store_data.compare_prices(product_id),
    }


def run_baseline(product_id: str, model: str, api_key: str | None, out_dir: Path) -> dict:
    """One prompt, one call, all four deliverables."""
    llm = build_llm(model, api_key)
    data = tool_data(product_id)
    prompt = (
        "You are an e-commerce growth expert. Using ONLY the data below, write four "
        "deliverables for product " + product_id + ". The {product_id} placeholders in the "
        "briefs refer to this product. Separate them with these exact header lines:\n"
        + "\n".join(f"=== {title.upper()} ===" for _, title, _ in DELIVERABLES)
        + "\n\nBRIEFS\n" + _briefs().replace("{product_id}", product_id)
        + "\n\nDATA (JSON)\n" + json.dumps(data, ensure_ascii=False)
    )
    started = datetime.now()
    text = str(llm.call([{"role": "user", "content": prompt}]))
    seconds = round((datetime.now() - started).total_seconds())

    parts = re.split(r"^=+\s*(.+?)\s*=+\s*$", text, flags=re.MULTILINE)
    sections = {h.strip().upper(): body.strip() for h, body in zip(parts[1::2], parts[2::2])}
    out_dir.mkdir(parents=True, exist_ok=True)
    for _, title, filename in DELIVERABLES:
        (out_dir / filename).write_text(sections.get(title.upper(), ""), encoding="utf-8")
    usage = llm.get_token_usage_summary()
    meta = {
        "system": "single prompt",
        "model": model,
        "seconds": seconds,
        "tokens": {
            "total": usage.total_tokens, "prompt": usage.prompt_tokens,
            "completion": usage.completion_tokens, "requests": usage.successful_requests,
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_outputs(folder: Path) -> dict[str, str]:
    return {key: (folder / f).read_text(encoding="utf-8") if (folder / f).exists() else ""
            for key, _, f in DELIVERABLES}


# ------------------------------------------------------------------ automatic checks
def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower().replace("\n", " ")).strip()


def quotes_in(text: str) -> list[str]:
    """Quoted passages of 4+ words: "..." or “...”."""
    found = re.findall(r'["“]([^"”\n]{12,300})["”]', text)
    return [q for q in found if len(q.split()) >= 4]


def _quote_found(quote: str, corpus: str) -> bool:
    """A quote counts as real if every part (split at "..." ellipses) appears in a review."""
    parts = [_norm(x) for x in re.split(r"\.\.\.|…", quote)]
    parts = [x for x in parts if len(x.split()) >= 2]
    return bool(parts) and all(x[:60] in corpus for x in parts)


def quote_grounding(texts: list[str], reviews: list[dict]) -> dict:
    """Hallucination check: are the quoted customer words really in the reviews?"""
    corpus = " | ".join(_norm(r["text"]) + " " + _norm(r.get("title", "")) for r in reviews)
    quotes = [q for t in texts for q in quotes_in(t)]
    matched = [q for q in quotes if _quote_found(q, corpus)]
    return {
        "quotes": len(quotes),
        "grounded": len(matched),
        "score": round(len(matched) / len(quotes), 2) if quotes else None,
        "invented_examples": [q for q in quotes if q not in matched][:3],
    }


def _amounts(text: str) -> set[int]:
    nums = re.findall(r"(?:₹|rs\.?|inr)\s*([0-9][0-9,]*)", text, flags=re.IGNORECASE)
    return {int(n.replace(",", "")) for n in nums if n.replace(",", "").isdigit()}


def price_accuracy(pricing_text: str, prices: dict) -> dict:
    real = {prices["our_price"]} | {c["price"] for c in prices["competitors"]}
    stated = _amounts(pricing_text)
    hit = real & stated
    return {"real_prices": len(real), "stated_correctly": len(hit), "score": round(len(hit) / len(real), 2)}


def _field(text: str, label: str) -> str | None:
    m = re.search(rf"{label}[^:\n]*:\**\s*(.+)", text, flags=re.IGNORECASE)
    return m.group(1).strip().strip("*`\"' ") if m else None


def seo_format(seo_text: str) -> dict:
    title, meta = _field(seo_text, "SEO title"), _field(seo_text, "meta description")
    faq = seo_text[seo_text.lower().find("faq"):] if "faq" in seo_text.lower() else ""
    questions = len(re.findall(r"\?", faq))
    checks = {
        "title_found": title is not None,
        "title_max_60": bool(title) and len(title) <= 60,
        "meta_max_155": bool(meta) and len(meta) <= 155,
        "faq_4_questions": questions >= 4,
    }
    return {**checks, "score": round(sum(checks.values()) / len(checks), 2)}


def campaign_completeness(text: str) -> dict:
    t = text.lower()
    checks = {
        "budget_50k": bool(re.search(r"50,?000|50k", t)),
        "kpis": any(k in t for k in ("cost per lead", "cpl", "conversion rate", "kpi")),
        "instagram": "instagram" in t or "reels" in t,
        "google_ads": "google" in t,
        "email": "email" in t,
        "whatsapp": "whatsapp" in t,
        "calendar": bool(re.search(r"\b(day|week) ?\d", t)),
    }
    return {**checks, "score": round(sum(checks.values()) / len(checks), 2)}


def insight_carryover(outputs: dict[str, str], review_stats: dict) -> dict:
    """Do the SEO page and the campaign address what customers actually complain about?"""
    complaints = review_stats.get("complaint_keywords", [])[:5]
    later = (outputs["seo"] + " " + outputs["campaign"]).lower()
    used = [w for w in complaints if w in later]
    return {"complaints": complaints, "addressed": used,
            "score": round(len(used) / len(complaints), 2) if complaints else None}


def auto_checks(outputs: dict[str, str], product_id: str) -> dict:
    stats = store_data.analyze_reviews(product_id, include_all=True)
    checks = {
        # Only the review report is meant to quote customers; quotes elsewhere are ad copy.
        "quote_grounding": quote_grounding([outputs["review"]], stats["reviews"]),
        "price_accuracy": price_accuracy(outputs["pricing"], store_data.compare_prices(product_id)),
        "seo_format": seo_format(outputs["seo"]),
        "campaign_completeness": campaign_completeness(outputs["campaign"]),
        "insight_carryover": insight_carryover(outputs, stats),
    }
    scores = [c["score"] for c in checks.values() if c.get("score") is not None]
    checks["overall"] = round(sum(scores) / len(scores), 2) if scores else None
    return checks


# ------------------------------------------------------------------ LLM judge
def _parse_json(text: str) -> dict:
    start = text.find("{")
    if start < 0:
        raise ValueError("Judge did not return JSON")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])  # ignores anything after the JSON
    return obj


def _judge_once(llm, facts: dict, first: dict[str, str], second: dict[str, str]) -> dict:
    blocks = []
    for key, title, _ in DELIVERABLES:
        blocks.append(f"## {title}\n### Output A\n{first[key]}\n\n### Output B\n{second[key]}")
    prompt = (
        "You are a strict, hard-to-impress senior e-commerce reviewer. Reserve 9-10 for "
        "genuinely excellent work; most competent work scores 5-8. Two systems wrote the same four "
        "deliverables from the same data. Judge each deliverable independently. Check claims "
        "against the FACTS; penalise invented numbers or quotes. Ignore length unless it hurts "
        "quality. Score 1-10 per criterion.\n\nCRITERIA\n"
        + "\n".join(f"- {k}: {v}" for k, v in CRITERIA.items())
        + "\n\nFACTS (ground truth)\n" + json.dumps(facts, ensure_ascii=False)
        + "\n\n" + "\n\n".join(blocks)
        + "\n\nReply with JSON only, in this shape:\n"
        '{"review": {"A": {"grounding": 0, "specificity": 0, "completeness": 0, "coherence": 0}, '
        '"B": {...same...}, "winner": "A|B|tie", "reason": "one sentence"}, '
        '"pricing": {...}, "seo": {...}, "campaign": {...}}'
    )
    return _parse_json(str(llm.call([{"role": "user", "content": prompt}])))


def judge(crew_out: dict, base_out: dict, product_id: str, model: str, api_key: str | None,
          seed: int = 0) -> dict:
    """Blind pairwise judging, run twice with positions swapped."""
    llm = build_llm(model, api_key)
    stats = store_data.analyze_reviews(product_id)
    facts = {
        "product": store_data.get_product(product_id)["name"],
        "review_stats": {k: stats[k] for k in ("review_count", "average_rating", "rating_distribution",
                                                "positive_share", "negative_share", "complaint_keywords")},
        "sample_review_texts": [r["text"] for r in stats["reviews"]],
        "prices": {k: v for k, v in store_data.compare_prices(product_id).items() if k != "rule_based_suggestion"},
    }
    crew_first = random.Random(seed).random() < 0.5
    rounds = []
    for swap in (False, True):
        a_is_crew = crew_first != swap
        a, b = (crew_out, base_out) if a_is_crew else (base_out, crew_out)
        verdict = _judge_once(llm, facts, a, b)
        rounds.append((a_is_crew, verdict))

    result = {}
    for key, _, _ in DELIVERABLES:
        scores = {"crew": {c: [] for c in CRITERIA}, "baseline": {c: [] for c in CRITERIA}}
        winners, reasons = [], []
        for a_is_crew, verdict in rounds:
            v = verdict.get(key, {})
            name = {"A": "crew" if a_is_crew else "baseline", "B": "baseline" if a_is_crew else "crew"}
            for side in ("A", "B"):
                for c in CRITERIA:
                    val = v.get(side, {}).get(c)
                    if isinstance(val, (int, float)):
                        scores[name[side]][c].append(val)
            winners.append(name.get(v.get("winner"), "tie"))
            reasons.append(v.get("reason", ""))
        avg = {s: {c: round(sum(x) / len(x), 1) if x else None for c, x in crit.items()}
               for s, crit in scores.items()}
        winner = winners[0] if len(set(winners)) == 1 else "tie"  # must agree in both orders
        result[key] = {"scores": avg, "winner": winner, "votes": winners, "reasons": reasons}
    return result


# ------------------------------------------------------------------ summary
def summarise(products: list[dict]) -> dict:
    wins = {"crew": 0, "baseline": 0, "tie": 0}
    crit = {s: {c: [] for c in CRITERIA} for s in ("crew", "baseline")}
    auto = {"crew": [], "baseline": []}
    tokens = {"crew": [], "baseline": []}
    for p in products:
        for key, _, _ in DELIVERABLES:
            j = p["judge"][key]
            wins[j["winner"]] += 1
            for s in crit:
                for c in CRITERIA:
                    if j["scores"][s][c] is not None:
                        crit[s][c].append(j["scores"][s][c])
        for s in auto:
            if p[s]["auto"]["overall"] is not None:
                auto[s].append(p[s]["auto"]["overall"])
            tokens[s].append(p[s]["meta"].get("tokens", {}).get("total", 0))

    def avg(xs):
        return round(sum(xs) / len(xs), 2) if xs else None

    total = sum(wins.values()) or 1
    return {
        "deliverables_judged": total,
        "win_rate": {k: round(v / total, 2) for k, v in wins.items()},
        "wins": wins,
        "judge_scores": {s: {c: avg(v) for c, v in cs.items()} for s, cs in crit.items()},
        "judge_overall": {s: avg([x for v in cs.values() for x in v]) for s, cs in crit.items()},
        "auto_overall": {s: avg(v) for s, v in auto.items()},
        "avg_tokens": {s: round(avg(v) or 0) for s, v in tokens.items()},
    }
