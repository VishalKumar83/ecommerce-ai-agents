"""Streamlit dashboard for the AI-agent e-commerce crew.

Run locally:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import os
import sys
import threading
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# CrewAI prints emoji logs; make the Windows console accept them.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from ecom_crew.tools import store_data  # noqa: E402

OUTPUT_ROOT = ROOT / "outputs"       # reports from runs in this app (not committed)
DEMO_ROOT = ROOT / "demo_outputs"    # sample reports committed to the repo for instant demos

MODELS = {
    "gemini/gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite (free, fastest)",
    "gemini/gemini-3.8-flash": "Gemini 3.8 Flash (free, smarter, lower quota)",
}
REPORTS = [
    ("Review insights", "1_review_insights.md", ":material/reviews:"),
    ("Pricing strategy", "2_pricing_strategy.md", ":material/sell:"),
    ("SEO product page", "3_seo_product_page.md", ":material/travel_explore:"),
    ("Marketing campaign", "4_marketing_campaign.md", ":material/campaign:"),
]

st.set_page_config(
    page_title="AI agent e-commerce crew",
    page_icon=":material/smart_toy:",
    layout="wide",
)


# ---------------------------------------------------------------- helpers
def secret(name: str, default=None):
    """Read from Streamlit secrets, then environment variables."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # no secrets file locally
        pass
    return os.getenv(name, default)


@st.cache_data
def load_products() -> list[dict]:
    return store_data.get_products()


@st.cache_data
def load_review_stats(product_id: str) -> dict:
    return store_data.analyze_reviews(product_id)


@st.cache_data
def load_price_stats(product_id: str) -> dict:
    return store_data.compare_prices(product_id)


@st.cache_resource
def run_guard() -> dict:
    """Shared by every visitor: one crew run at a time + a daily cap on the demo key."""
    return {"lock": threading.Lock(), "day": date.today(), "runs": 0}


def shared_runs_left(limit: int) -> int:
    guard = run_guard()
    if guard["day"] != date.today():
        guard["day"], guard["runs"] = date.today(), 0
    return max(limit - guard["runs"], 0)


def money(value: float) -> str:
    return f"₹{value:,.0f}"


# ---------------------------------------------------------------- sidebar
products = load_products()
product_ids = [p["id"] for p in products]
names = {p["id"]: p["name"] for p in products}

with st.sidebar:
    st.header("Settings", anchor=False)
    product_id = st.selectbox(
        "Product", product_ids, format_func=lambda pid: f"{names[pid]} ({pid})", key="product"
    )
    model = st.selectbox(
        "LLM model",
        list(MODELS),
        index=list(MODELS).index(secret("MODEL", "gemini/gemini-3.5-flash-lite"))
        if secret("MODEL", "gemini/gemini-3.5-flash-lite") in MODELS
        else 0,
        format_func=MODELS.get,
        key="model",
    )
    process = st.segmented_control(
        "Orchestration",
        ["sequential", "hierarchical"],
        default="sequential",
        required=True,
        format_func=str.capitalize,
        key="process",
        help="Sequential: fixed pipeline. Hierarchical: a manager agent plans and assigns the work.",
    )

    st.divider()
    own_key = st.text_input(
        "Your Gemini API key (optional)",
        type="password",
        key="api_key",
        help="Free key from aistudio.google.com/apikey. Used only for this session, never stored.",
    )
    shared_key = secret("GEMINI_API_KEY")
    daily_limit = int(secret("DAILY_RUN_LIMIT", 15))
    if own_key:
        st.caption(":material/key: Using your own key.")
    elif shared_key:
        st.caption(f":material/key: Using the demo key · {shared_runs_left(daily_limit)} runs left today.")
    else:
        st.caption(":material/key_off: No API key set. Add one above to run the agents.")

product = next(p for p in products if p["id"] == product_id)
reviews = load_review_stats(product_id)
prices = load_price_stats(product_id)

# ---------------------------------------------------------------- header
st.title("AI agent e-commerce crew", anchor=False)
st.caption(
    "Four AI agents built with CrewAI work as one team: they analyze customer reviews, "
    "track competitor prices, write SEO product pages and plan lead-generation campaigns."
)

view = st.segmented_control(
    "View",
    ["Product insights", "AI agent team", "How it works"],
    default="Product insights",
    required=True,
    key="view",
    label_visibility="collapsed",
)

# ---------------------------------------------------------------- insights
if view == "Product insights":
    st.subheader(product["name"], anchor=False)
    st.caption(f"{product['category']} · {product['target_audience']}")

    gap = prices["gap_vs_average_pct"]
    with st.grid(4, gap="small", min_column_width=180):
        st.metric(
            "Our price",
            money(prices["our_price"]),
            f"{gap:+.1f}% vs market" if gap else 0,
            delta_color="inverse",
            delta_description=None if gap else "same as market average",
            help="Compared with the average in-stock competitor price.",
            border=True,
            height="stretch",
        )
        st.metric(
            "Competitor average",
            money(prices["competitor_average_in_stock"]),
            f"lowest {money(prices['lowest_in_stock']['price'])}",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Average rating",
            f"{reviews['average_rating']} / 5",
            f"{reviews['review_count']} reviews",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "Happy customers",
            f"{reviews['positive_share']:.0%}",
            f"{reviews['negative_share']:.0%} unhappy",
            delta_color="off",
            delta_arrow="off",
            help="Share of 4–5 star reviews, and of 1–2 star reviews.",
            border=True,
            height="stretch",
        )

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Price vs competitors**")
        st.caption(f"Market position: {prices['market_position']}")
        rows = [("Our store", prices["our_price"], "In stock", True)] + [
            (c["competitor"], c["price"], "In stock" if c["in_stock"] else "Out of stock", False)
            for c in prices["competitors"]
        ]
        # Two series on one stack: our bar and competitor bars get different colors.
        price_df = pd.DataFrame(
            {
                "seller": [r[0] for r in rows],
                "Our store": [r[1] if r[3] else None for r in rows],
                "Competitors": [None if r[3] else r[1] for r in rows],
                "stock": [r[2] for r in rows],
            }
        )
        bar = {"type": "bar", "stack": "price", "label": {"show": True, "position": "top"}}
        st.echarts_chart(
            {
                "legend": {"bottom": 0},
                "tooltip": {"trigger": "item", "valueFormatter": "₹%,d"},
                "grid": {"top": 30, "bottom": 60},
                "dataset": {"source": price_df},
                "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 30}},
                "yAxis": {"type": "value", "min": 0},
                "series": [
                    {**bar, "name": "Our store", "encode": {"x": "seller", "y": "Our store"}},
                    {
                        **bar,
                        "name": "Competitors",
                        "encode": {"x": "seller", "y": "Competitors", "tooltip": ["Competitors", "stock"]},
                        "markLine": {
                            "symbol": "none",
                            "data": [{"yAxis": prices["competitor_average_in_stock"]}],
                            "label": {"formatter": "Market avg", "position": "insideEndTop"},
                        },
                    },
                ],
            },
            height=300,
            alt=f"Our price {money(prices['our_price'])} compared with {len(prices['competitors'])} competitors; "
            f"we are {prices['market_position']}",
        )
        if prices["out_of_stock_competitors"]:
            st.caption(f"Out of stock: {', '.join(prices['out_of_stock_competitors'])}")

    with right, st.container(border=True):
        st.markdown("**Rating distribution**")
        st.caption(f"Top keywords: {', '.join(reviews['top_keywords'][:6])}")
        dist = pd.DataFrame(
            {"stars": [f"{s} star" for s in reviews["rating_distribution"]],
             "reviews": list(reviews["rating_distribution"].values())}
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": dist},
                "xAxis": {"type": "value", "minInterval": 1},
                "yAxis": {"type": "category", "inverse": True},
                "series": [{"type": "bar", "encode": {"x": "reviews", "y": "stars"},
                            "label": {"show": True, "position": "right"}}],
            },
            height=300,
            alt=f"Rating distribution, average {reviews['average_rating']} out of 5",
        )

    with st.container(border=True):
        st.markdown("**Customer reviews**")
        review_df = pd.DataFrame(reviews["reviews"])[["rating", "sentiment", "text"]]
        st.dataframe(
            review_df,
            hide_index=True,
            column_config={
                "rating": st.column_config.NumberColumn("Rating", format="%d ⭐"),
                "sentiment": st.column_config.ProgressColumn(
                    "Sentiment", min_value=-1, max_value=1, format="%.2f",
                    help="Keyword-based score from -1 (negative) to +1 (positive)",
                ),
                "text": st.column_config.TextColumn("Review", width="large"),
            },
            alt=f"{reviews['review_count']} customer reviews with rating and sentiment",
        )
    st.caption("These numbers are computed in Python by the agents' tools, so they cost no LLM tokens.")

# ---------------------------------------------------------------- agents
elif view == "AI agent team":
    run_dir = OUTPUT_ROOT / product_id
    api_key = own_key or shared_key
    using_shared = not own_key

    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader(f"Run the agent team for {product['name']}", anchor=False)
        clicked = st.button(
            "Run agents", icon=":material/play_arrow:", type="primary", disabled=not api_key
        )
    st.caption(
        "Takes about 1–3 minutes on the free tier. The agents share their results, and the "
        "marketer can ask the other agents questions before it writes the campaign."
    )

    if clicked:
        from ecom_crew.runner import run_crew  # heavy import: only when needed

        guard = run_guard()
        if using_shared and shared_runs_left(daily_limit) == 0:
            st.warning(
                "The demo key has used today's free runs. Add your own free Gemini key in "
                "the sidebar, or view the saved example reports below.",
                title="Daily demo limit reached",
            )
        elif not guard["lock"].acquire(blocking=False):
            st.warning("Another visitor's agents are running right now. Try again in a minute.",
                       title="Agents are busy")
        else:
            try:
                if using_shared:
                    guard["runs"] += 1
                with st.status("The agents are working…", expanded=True) as status:
                    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

                    ctx = get_script_run_ctx()
                    status.write(":material/hourglass_top: Review analyst and pricing analyst started")

                    def on_task_done(task_output) -> None:
                        add_script_run_ctx(threading.current_thread(), ctx)
                        status.write(f":material/check_circle: {task_output.agent} finished")

                    meta = run_crew(
                        product_id, run_dir, model=model, api_key=api_key,
                        process=process, on_task_done=on_task_done,
                    )
                    status.update(
                        label=f"Done in {meta['seconds']} seconds", state="complete", expanded=False
                    )
            except Exception as exc:  # show a clear message instead of a stack trace
                text = str(exc)
                if "429" in text or "quota" in text.lower() or "rate" in text.lower():
                    st.error("The free Gemini quota is used up for now. Wait a minute and try again, "
                             "or use your own free key.", title="Rate limit reached")
                elif "api key" in text.lower() or "401" in text or "403" in text:
                    st.error("The Gemini API key was rejected. Check the key and try again.",
                             title="Invalid API key")
                else:
                    st.error(f"The agents stopped with an error: {text[:400]}", title="Run failed")
            finally:
                guard["lock"].release()

    from ecom_crew.runner import load_reports

    saved = load_reports(run_dir) or load_reports(DEMO_ROOT / product_id)
    if saved is None:
        st.info(
            "No reports for this product yet. Click **Run agents** to generate them.",
            title="Nothing to show yet",
            icon=":material/info:",
        )
    else:
        reports, meta = saved
        source = "Example run" if not (run_dir / REPORTS[0][1]).exists() else "Latest run"
        if meta:
            st.caption(
                f"{source} · {meta.get('generated_at', '')} · {meta.get('model', '')} · "
                f"{meta.get('process', '')}"
            )
        choice = st.segmented_control(
            "Report",
            [r[0] for r in REPORTS],
            default=REPORTS[0][0],
            required=True,
            key="report",
            format_func=lambda name: next(f"{icon} {name}" for n, _, icon in REPORTS if n == name),
            label_visibility="collapsed",
        )
        filename = next(f for n, f, _ in REPORTS if n == choice)
        with st.container(border=True):
            st.markdown(reports[filename])
        st.download_button(
            f"Download {choice.lower()}",
            reports[filename],
            file_name=f"{product_id}_{filename}",
            mime="text/markdown",
            icon=":material/download:",
        )

# ---------------------------------------------------------------- about
else:
    st.subheader("How the agents work together", anchor=False)
    st.mermaid_chart(
        """
flowchart TD
    D[(Store data: products, reviews, competitor prices)] --> R[Review analyst]
    D --> P[Pricing analyst]
    R -->|review insights| S[SEO writer]
    P -->|pricing strategy| S
    R --> M[Growth marketer]
    P --> M
    S -->|SEO page| M
    M -.->|asks follow-up questions| R
    M --> C([Lead-gen marketing campaign])
""",
        alt="Review and pricing analysts feed the SEO writer; all three feed the growth marketer, "
        "who can ask them questions and produces the campaign",
    )
    agents = pd.DataFrame(
        [
            ["Review analyst", "Finds what customers love and hate, with numbers and quotes", "Review analyzer, catalog"],
            ["Pricing analyst", "Compares prices with competitors and recommends a price and promo", "Price tracker, catalog"],
            ["SEO writer", "Writes the SEO title, meta, keywords, description, FAQ and slug", "Catalog"],
            ["Growth marketer", "Plans the lead-gen campaign and can delegate to the other agents", "Catalog, delegation"],
        ],
        columns=["Agent", "What it does", "Tools"],
    )
    st.table(agents.set_index("Agent"), alt="The four agents, their jobs and their tools")
    st.markdown(
        "**Tech stack:** Python · CrewAI (multi-agent orchestration) · Google Gemini (free-tier LLM) · "
        "Streamlit (dashboard) · pytest\n\n"
        "**Collaboration:** shared task context, agent delegation, and two orchestration modes "
        "(sequential pipeline or a manager agent in hierarchical mode)."
    )
    repo = secret("REPO_URL")
    if repo:
        st.link_button("View the source code", repo, icon=":material/code:")
