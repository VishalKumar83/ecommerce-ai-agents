"""The e-commerce AI crew: 4 specialist agents that share work and talk to each other.

How the agents collaborate:
  * Task context  - the SEO writer receives the review + pricing reports, and the
    marketing strategist receives all three reports.
  * Delegation    - the marketing strategist has allow_delegation=True, so it can
    ask any other agent a question or hand it a sub-task mid-run.
  * Hierarchical  - with process="hierarchical" a manager LLM plans the work and
    assigns tasks to whichever agent fits best.
"""
from __future__ import annotations

import os

from crewai import LLM, Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task

from .tools.crew_tools import competitor_price_tool, product_catalog_tool, review_analyzer_tool

# Free tiers allow only a few requests per minute; CrewAI waits instead of failing.
RPM_LIMIT = int(os.getenv("MAX_RPM", "8"))
DEFAULT_MODEL = "gemini/gemini-3.5-flash-lite"  # free tier on Google AI Studio
TASK_LABELS = {
    "review_analysis_task": ("Review analyst", "1_review_insights.md"),
    "price_analysis_task": ("Pricing analyst", "2_pricing_strategy.md"),
    "seo_content_task": ("SEO writer", "3_seo_product_page.md"),
    "marketing_campaign_task": ("Growth marketer", "4_marketing_campaign.md"),
}


def build_llm(model: str | None = None, api_key: str | None = None) -> LLM:
    """Create the LLM shared by every agent.

    Default is Google Gemini, which has a free tier (key from aistudio.google.com).
    Any CrewAI/LiteLLM model string also works, e.g. "groq/<model>" or
    "anthropic/claude-sonnet-5-5" (install the matching crewai extra).
    """
    model = model or os.getenv("MODEL", DEFAULT_MODEL)
    api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    kwargs = {"api_key": api_key} if api_key and model.startswith("gemini/") else {}
    return LLM(model=model, max_tokens=8192, **kwargs)


@CrewBase
class EcommerceCrew:
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(
        self,
        process: str = "sequential",
        model: str | None = None,
        api_key: str | None = None,
        output_dir: str | None = None,
        task_callback=None,
    ) -> None:
        self.process = process
        self.llm = build_llm(model, api_key)
        self.output_dir = output_dir or os.getenv("ECOM_OUTPUT_DIR", "outputs")
        self.task_callback = task_callback

    def _out(self, filename: str) -> str:
        return f"{self.output_dir}/{filename}"

    # ---------- Agents ----------
    @agent
    def review_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["review_analyst"],
            tools=[review_analyzer_tool, product_catalog_tool],
            llm=self.llm,
            verbose=True,
        )

    @agent
    def price_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["price_analyst"],
            tools=[competitor_price_tool, product_catalog_tool],
            llm=self.llm,
            verbose=True,
        )

    @agent
    def seo_copywriter(self) -> Agent:
        return Agent(
            config=self.agents_config["seo_copywriter"],
            tools=[product_catalog_tool],
            llm=self.llm,
            verbose=True,
        )

    @agent
    def marketing_strategist(self) -> Agent:
        return Agent(
            config=self.agents_config["marketing_strategist"],
            tools=[product_catalog_tool],
            llm=self.llm,
            allow_delegation=True,  # can ask the other agents questions
            verbose=True,
        )

    # ---------- Tasks ----------
    @task
    def review_analysis_task(self) -> Task:
        return Task(
            config=self.tasks_config["review_analysis_task"],
            output_file=self._out("1_review_insights.md"),
        )

    @task
    def price_analysis_task(self) -> Task:
        return Task(
            config=self.tasks_config["price_analysis_task"],
            output_file=self._out("2_pricing_strategy.md"),
        )

    @task
    def seo_content_task(self) -> Task:
        return Task(
            config=self.tasks_config["seo_content_task"],
            context=[self.review_analysis_task(), self.price_analysis_task()],
            output_file=self._out("3_seo_product_page.md"),
        )

    @task
    def marketing_campaign_task(self) -> Task:
        return Task(
            config=self.tasks_config["marketing_campaign_task"],
            context=[
                self.review_analysis_task(),
                self.price_analysis_task(),
                self.seo_content_task(),
            ],
            output_file=self._out("4_marketing_campaign.md"),
        )

    # ---------- Crew ----------
    @crew
    def crew(self) -> Crew:
        if self.process == "hierarchical":
            # A manager agent plans the work and assigns it to the specialists.
            return Crew(
                agents=self.agents,
                tasks=self.tasks,
                process=Process.hierarchical,
                manager_llm=self.llm,
                max_rpm=RPM_LIMIT,
                task_callback=self.task_callback,
                verbose=True,
            )
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            max_rpm=RPM_LIMIT,
            task_callback=self.task_callback,
            verbose=True,
        )
