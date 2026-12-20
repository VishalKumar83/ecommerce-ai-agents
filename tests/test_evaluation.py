"""Evaluation logic tests. A fake LLM stands in for Gemini, so no API calls are made."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["ECOM_DATA_DIR"] = str(ROOT / "data")
sys.path.insert(0, str(ROOT / "src"))

from ecom_crew import evaluation as ev  # noqa: E402

REVIEWS = [{"text": "Amazing battery life, easily lasts my whole week of commuting.", "title": ""}]


def test_quote_grounding_catches_invented_quotes():
    text = 'Customers say "amazing battery life, easily lasts my whole week" but also "the box exploded on day one".'
    g = ev.quote_grounding([text], REVIEWS)
    assert g["quotes"] == 2 and g["grounded"] == 1 and g["score"] == 0.5
    assert g["invented_examples"] == ["the box exploded on day one"]


def test_price_accuracy():
    prices = {"our_price": 2499, "competitors": [{"price": 2299}, {"price": 2699}]}
    r = ev.price_accuracy("We are at ₹2,499; ShopKart sells at Rs 2299.", prices)
    assert r == {"real_prices": 3, "stated_correctly": 2, "score": 0.67}


def test_seo_format():
    page = ("**SEO title:** AeroFit Earbuds Pro | 36h Battery ANC\n"
            "**Meta description:** Short and sweet.\n## FAQ\nQ1?\nQ2?\nQ3?\nQ4?")
    r = ev.seo_format(page)
    assert r["title_max_60"] and r["meta_max_155"] and r["faq_4_questions"] and r["score"] == 1.0


def test_campaign_completeness():
    text = "Budget INR 50,000. KPI: cost per lead. Instagram Reels, Google Search, Email, WhatsApp. Week 1: launch."
    assert ev.campaign_completeness(text)["score"] == 1.0
    assert ev.campaign_completeness("Post on Instagram.")["score"] < 0.3


class FakeLLM:
    """Always prefers output A, so a swapped second round must produce a tie."""
    def __init__(self, reply):
        self.reply = reply

    def call(self, messages):
        return self.reply

    def get_token_usage_summary(self):
        class U:
            total_tokens = prompt_tokens = completion_tokens = successful_requests = 1
        return U()


def _verdict(winner):
    side = {c: 7 for c in ev.CRITERIA}
    return json.dumps({k: {"A": side, "B": side, "winner": winner, "reason": "x"}
                       for k, _, _ in ev.DELIVERABLES})


def test_judge_position_bias_becomes_tie(monkeypatch):
    monkeypatch.setattr(ev, "build_llm", lambda *a, **k: FakeLLM(_verdict("A")))
    out = {k: "text" for k, _, _ in ev.DELIVERABLES}
    result = ev.judge(out, out, "P1001", "fake", None)
    assert all(r["winner"] == "tie" for r in result.values())  # A won both times = position bias


def test_baseline_splits_sections(monkeypatch, tmp_path):
    reply = "\n".join(f"=== {t.upper()} ===\nbody of {k}" for k, t, _ in ev.DELIVERABLES)
    monkeypatch.setattr(ev, "build_llm", lambda *a, **k: FakeLLM(reply))
    ev.run_baseline("P1001", "fake", None, tmp_path)
    assert (tmp_path / "4_marketing_campaign.md").read_text() == "body of campaign"
    assert json.loads((tmp_path / "meta.json").read_text())["tokens"]["requests"] == 1


def test_parse_json_ignores_trailing_text():
    assert ev._parse_json('Sure! {"a": 1} and also {"b": 2}') == {"a": 1}


def test_quote_with_ellipsis_is_grounded():
    g = ev.quote_grounding(['"Amazing battery life ... my whole week of commuting"'], REVIEWS)
    assert g["grounded"] == 1
