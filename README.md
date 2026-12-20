# 🛒 AI-Agent Powered E-Commerce Crew

A multi-agent system built with **[CrewAI](https://www.crewai.com/)** where four specialised AI agents work together like a real growth team for an online store. They analyse customer reviews, track competitor prices, write SEO product pages, and build lead-generation marketing campaigns — and they **share their results and talk to each other** to do it.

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

## Project structure

```
ecommerce-ai-agents/
├── streamlit_app.py            # dashboard (entry point for Streamlit Cloud)
├── main.py                     # CLI entry point
├── demo_outputs/               # saved example reports shown instantly in the demo
├── data/                       # sample store data (swap for a DB / Shopify API / scraper)
│   ├── products.json
│   ├── reviews.json
│   └── competitor_prices.json
├── src/ecom_crew/
│   ├── crew.py                 # agents, tasks, crew + orchestration
│   ├── runner.py               # runs the crew for the dashboard, loads reports
│   ├── config/
│   │   ├── agents.yaml         # roles, goals, backstories
│   │   └── tasks.yaml          # task instructions + expected outputs
│   └── tools/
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
pytest                                   # test the tools (no API calls)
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

- Replace the JSON files with live data: a scraper for competitor prices, Shopify/WooCommerce API for products and reviews.
- Schedule daily price checks and alert when a competitor undercuts you.
- Add a 5th agent: inventory forecaster or customer-support reply writer.
- Push campaigns straight to Mailchimp / Meta Ads via their APIs.

## Resume bullet (example)

> **AI-Agent E-Commerce Automation (Python, CrewAI, Gemini, Streamlit)** – Built and deployed a multi-agent system where 4 specialised AI agents (review analysis, competitor pricing, SEO copywriting, lead-gen marketing) collaborate via shared context and delegation to automatically produce pricing strategy, SEO product pages and multi-channel marketing campaigns; supports sequential and manager-led hierarchical orchestration, with unit-tested custom tools and a live Streamlit dashboard.

## Interview talking points

- **Why multi-agent instead of one big prompt?** Each agent has a narrow role, its own tools and focused context → better quality, easier debugging, reusable parts.
- **Why keep tool logic in plain Python?** Deterministic numbers (averages, price gaps) are computed in code, not guessed by the LLM, and can be unit tested.
- **Sequential vs hierarchical?** Sequential is predictable and cheaper; hierarchical adapts the plan but uses more tokens.
- **Cost control:** free-tier Gemini, `max_rpm` throttling, one run at a time and a daily cap on the public demo.
- **LLM-agnostic:** CrewAI stays the same; switching to Claude, GPT or Llama is one `MODEL` setting.
