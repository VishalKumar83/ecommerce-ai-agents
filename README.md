# 🛒 AI-Agent Powered E-Commerce Crew

A multi-agent system built with **[CrewAI](https://www.crewai.com/)** where four specialised AI agents work together like a real growth team for an online store. They analyse customer reviews, track competitor prices, write SEO product pages, and build lead-generation marketing campaigns — and they **share their results and talk to each other** to do it.

- **Real data:** 5 real Flipkart products, 5,500+ real customer reviews and real competitor prices.
- **Free:** runs on Google Gemini's free tier, so no paid tokens are needed.
- **Measured:** compared against a single-prompt baseline, using a blind LLM judge and automatic hallucination checks.
- **Live dashboard:** built with Streamlit and deployable for free.

**🔗 Live demo: [ecommerce-ai-agents.streamlit.app](https://ecommerce-ai-agents.streamlit.app)**. Browse the real data, read the agents' reports and the evaluation, or paste a free Gemini key in the sidebar to run the agents live.

### 📊 Results (5 real products × 4 deliverables, Gemini free tier)

| | 4-agent crew | Single prompt |
|---|---|---|
| Blind judge wins (both A/B orders agree) | **16** | 0 (4 ties) |
| Judge score, 1–10 | **8.4** | 7.4 |
| Real prices stated correctly | **100%** | 68% |
| Customer quotes found in real reviews | 93% | 93% |
| Tokens per product | 92.7k | 8.5k |
| Time per product | ~48 s | ~12 s |

**Takeaway:** the agent team is clearly better: it won every deliverable that wasn't a tie, and it never got a price wrong. That quality costs about 11× the tokens and 4× the time. Both systems quote customers equally faithfully.
Full breakdown: [eval/RESULTS.md](eval/RESULTS.md). Generator `gemini-3.5-flash-lite`, judge `gemini-3.8-flash`.

## The team

| # | Agent | What it does | Tools |
|---|-------|--------------|-------|
| 1 | **Review Intelligence Analyst** | Finds what customers love / hate, with numbers and quotes | Review Analyzer, Catalog |
| 2 | **Competitor Pricing Analyst** | Compares our price vs competitors (stock-aware), recommends price + promo | Price Tracker, Catalog |
| 3 | **SEO Content Writer** | Writes SEO title, meta, keywords, description, bullets, FAQ, slug | Catalog |
| 4 | **Head of Growth Marketing** ⭐ | Builds the lead-gen campaign: personas, lead magnet, ads, emails, WhatsApp, calendar, budget, KPIs | Catalog + **can delegate to / question the other 3 agents** |

## How the agents collaborate

```
 Review Analyst ──┐
                  ├──► SEO Writer ──┐
 Pricing Analyst ─┤                 ├──► Marketing Strategist ──► Campaign
                  └─────────────────┘         │  ▲
                                               └──┘ asks any agent follow-up questions
```

1. **Shared context** – each task's output is passed to the agents that need it (`context=[...]` in `crew.py`). The SEO writer uses review complaints to write FAQ answers; the marketer uses pricing to design the offer.
2. **Delegation** – the marketing strategist has `allow_delegation=True`, so mid-task it can ask e.g. the pricing analyst *"what discount can we afford?"*.
3. **Two orchestration modes**
   - `sequential` (default) – fixed pipeline, predictable and cheap.
   - `hierarchical` – a **manager agent** plans the work and assigns tasks dynamically.

## Real data

Products, prices, ratings and reviews come from the public Hugging Face dataset
[`ml-hub/flipkart-reviews`](https://huggingface.co/datasets/ml-hub/flipkart-reviews).
[`data/flipkart_catalog.json`](data/flipkart_catalog.json) picks 5 products we "sell" and their real rivals from the same dataset:

| Our product | Price | Real competitors |
|---|---|---|
| boAt Rockerz 510 headset | ₹1,199 | OnePlus Bullets Z2, Aroma NB119 |
| Crompton 75 L air cooler | ₹9,999 | Maharaja 65 L, Candes 60 L |
| Hindware Nevio chimney | ₹13,999 | Eurodomo, Glen, Whirlpool, Faber |
| Seagate One Touch 2 TB | ₹5,599 | WD 1.5 TB, WD Elements 2 TB, Seagate Expansion 1 TB |
| Pigeon electric kettle | ₹699 | Butterfly Rapid kettle |

The dataset lists no licence, so the review text is **downloaded at run time** (≈1 MB) and never committed.
Statistics use every review; the agents read a balanced sample of 30 (40% praise, 20% mixed, 40% complaints)
to keep free-tier token use low. Set `ECOM_DATASET=sample` to use the small hand-made sample instead.

## Evaluation: is a team of agents actually better?

`python evaluate.py` runs both systems on the same data and model:

- **Multi-agent crew**: the 4 CrewAI agents.
- **Single prompt**: one LLM call that gets the same tool data and all 4 briefs.

They are compared two ways:

1. **Automatic checks (no LLM, reproducible):**
   - **Quote grounding**: every quoted customer phrase is searched for in the real reviews. This is a hallucination check.
   - **Price accuracy**: do the stated prices match the real ones?
   - **SEO limits**: title ≤ 60 characters, meta description ≤ 155 characters, at least 4 FAQ questions.
   - **Campaign completeness**: are the budget, KPIs, 4 channels and a calendar all there?
   - **Complaints addressed**: do the SEO page and campaign tackle the real top complaints?
2. **A blind LLM judge** scores each deliverable on grounding, specificity, completeness and coherence. It judges twice, with the A/B order swapped. A win counts only when both orders agree, which cancels the judge's position bias.

Results go to `eval/results.json` and `eval/RESULTS.md`, and appear in the dashboard's **Evaluation** view. There you can also read both systems' outputs side by side.

## Project structure

```
ecommerce-ai-agents/
├── streamlit_app.py            # dashboard (entry point for Streamlit Cloud)
├── main.py                     # CLI entry point
├── evaluate.py                 # crew vs single-prompt evaluation
├── eval/                       # evaluation results (RESULTS.md, results.json)
├── demo_outputs/               # saved example reports shown instantly in the demo
├── data/                       # flipkart_catalog.json + small hand-made sample data
│   ├── products.json
│   ├── reviews.json
│   └── competitor_prices.json
├── src/ecom_crew/
│   ├── crew.py                 # agents, tasks, crew + orchestration
│   ├── runner.py               # runs the crew for the dashboard, loads reports
│   ├── evaluation.py           # baseline, automatic checks, blind judge
│   ├── config/
│   │   ├── agents.yaml         # roles, goals, backstories
│   │   └── tasks.yaml          # task instructions + expected outputs
│   └── tools/
│       ├── real_data.py        # builds the store data from real Flipkart reviews
│       ├── store_data.py       # pure-Python analytics (sentiment, price gap…)
│       └── crew_tools.py       # CrewAI @tool wrappers
├── tests/test_store_data.py    # tests for tool logic (no API key needed)
└── outputs/<PRODUCT_ID>/       # generated reports (1_… to 4_….md)
```

## Setup

Use **Python 3.10 – 3.13**. CrewAI's dependencies don't install on Python 3.14 yet. On Windows, keep the project in a short path such as `C:\projects\ecommerce-ai-agents`, because very long paths break loading some DLLs.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Get a **free Gemini API key** at <https://aistudio.google.com/apikey> (Google account, no credit card) and put it in `.env` as `GEMINI_API_KEY=...`.

The default model is `gemini/gemini-3.5-flash-lite`. Change `MODEL` to use another one, e.g. `gemini/gemini-3.8-flash`, or any provider CrewAI supports (install its extra, e.g. `crewai[anthropic]`). Free tiers allow only a few requests per minute, so the crew is throttled with `MAX_RPM` (default 8). It waits instead of failing.

## Run

```powershell
streamlit run streamlit_app.py           # dashboard (recommended)
python main.py                           # command line, one product (P1001)
python main.py --product P1003
python main.py --all                     # every product in the catalog
python main.py --process hierarchical    # manager agent orchestrates
python evaluate.py                       # crew vs single prompt (uses API calls)
pytest                                   # 14 tests, no API calls
```

For the dashboard, put the key in `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`) or paste it into the sidebar.

Each run writes four reports to `outputs/<PRODUCT_ID>/`:
`1_review_insights.md`, `2_pricing_strategy.md`, `3_seo_product_page.md`, `4_marketing_campaign.md`.

## Dashboard

| View | What you see |
|---|---|
| **Product insights** | Price vs competitors, rating distribution, KPIs and every review with a sentiment score. Computed in Python, so no API key is needed. |
| **AI agent team** | One click runs the 4 agents with live progress, then shows each report with a download button. |
| **How it works** | Diagram of how the agents pass work to each other, plus the tech stack. |

Protection for a public demo: only one crew runs at a time, the shared key has a daily run cap (`DAILY_RUN_LIMIT`), and visitors can paste their own free key instead.

**Instant demo for interviewers:** after one successful run, copy `outputs/<PRODUCT_ID>/` into `demo_outputs/<PRODUCT_ID>/` and commit it. The dashboard then shows those reports straight away, even if the free quota is used up.

## Deploy for free (Streamlit Community Cloud)

1. Push this project to a GitHub repository.
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app** and pick the repo.
3. Main file path: `streamlit_app.py`. Under **Advanced settings**, choose **Python 3.12 or 3.13**.
4. In **Secrets**, paste:
   ```toml
   GEMINI_API_KEY = "your-free-gemini-key"
   DAILY_RUN_LIMIT = 15
   REPO_URL = "https://github.com/<you>/ecommerce-ai-agents"
   ```
5. Click **Deploy**. You get a public link like `https://<name>.streamlit.app`. Put it on your resume and at the top of this README.

Free apps go to sleep after a few days without visitors. Opening the link wakes them up in about a minute.

## Ideas to extend it

- Connect live data: a Shopify/WooCommerce API for products and reviews, and a scheduled price checker.
- Schedule daily price checks and alert when a competitor undercuts you.
- Add a 5th agent: inventory forecaster or customer-support reply writer.
- Push campaigns straight to Mailchimp / Meta Ads via their APIs.

## Resume bullet (example)

> **AI-Agent E-Commerce Automation (Python, CrewAI, Gemini, Streamlit)** – Built and deployed a multi-agent system where 4 specialised AI agents (review analysis, competitor pricing, SEO copywriting, lead-gen marketing) collaborate via shared context and delegation to turn 5,500+ real Flipkart reviews and competitor prices into pricing strategy, SEO pages and marketing campaigns; built an evaluation harness (blind position-swapped LLM judge + automatic hallucination checks) where the crew beat a single-prompt baseline on 16/20 deliverables (0 losses) with 100% vs 68% price accuracy; deployed as a live Streamlit dashboard on a free-tier LLM.

## Interview talking points

- **Why multi-agent instead of one big prompt?** I measured it instead of assuming it: the crew won 16 of 20 deliverables (single prompt 0, 4 ties), and it stated every real price correctly where the single prompt got 68% right. It costs about 11× the tokens. Narrow roles, focused context and passing results between agents are the reasons it can win; the cost is more tokens.
- **How do you know the output isn't hallucinated?** Every quoted customer phrase is checked against the real reviews, and every price against the data.
- **How did you avoid judge bias?** The judge is blind to which system wrote what, and each comparison runs twice with the order swapped; a win needs both orders to agree.
- **Why keep tool logic in plain Python?** Deterministic numbers (averages, price gaps) are computed in code, not guessed by the LLM, and can be unit tested.
- **Sequential vs hierarchical?** Sequential is predictable and cheaper; hierarchical adapts the plan but uses more tokens.
- **Cost control:** free-tier Gemini, `max_rpm` throttling, one run at a time and a daily cap on the public demo.
- **LLM-agnostic:** CrewAI stays the same; switching to Claude, GPT or Llama is one `MODEL` setting.
