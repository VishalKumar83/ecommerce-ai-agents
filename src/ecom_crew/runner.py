"""Run the crew for the dashboard and read saved reports back. No Streamlit code here."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .crew import TASK_LABELS, EcommerceCrew

REPORT_FILES = [filename for _, filename in TASK_LABELS.values()]


def _product_name(product_id: str) -> str:
    from .tools.store_data import get_product

    return get_product(product_id)["name"]


def run_crew(
    product_id: str,
    output_dir: Path,
    *,
    model: str,
    api_key: str,
    process: str = "sequential",
    on_task_done=None,
) -> dict:
    """Run all four agents for one product. Reports are written to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    crew = EcommerceCrew(
        process=process,
        model=model,
        api_key=api_key,
        output_dir=str(output_dir),
        task_callback=on_task_done,
    ).crew()
    started = datetime.now()
    result = crew.kickoff(inputs={"product_id": product_id})

    # Also save each task's text ourselves, in case an output_file was not written.
    for task_output, filename in zip(result.tasks_output, REPORT_FILES):
        (output_dir / filename).write_text(task_output.raw or "", encoding="utf-8")

    usage = getattr(result, "token_usage", None)
    usage = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage or {})
    meta = {
        "system": "multi-agent crew",
        "tokens": {
            "total": usage.get("total_tokens", 0),
            "prompt": usage.get("prompt_tokens", 0),
            "completion": usage.get("completion_tokens", 0),
            "requests": usage.get("successful_requests", 0),
        },
        "product_id": product_id,
        "product_name": _product_name(product_id),
        "model": model,
        "process": process,
        "generated_at": started.strftime("%Y-%m-%d %H:%M"),
        "seconds": round((datetime.now() - started).total_seconds()),
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_reports(folder: Path, product_id: str | None = None) -> tuple[dict[str, str], dict] | None:
    """Return ({filename: markdown}, meta) if a complete run for this product is saved in folder.

    Reports made for a different product (e.g. from the sample data) are ignored.
    """
    if not all((folder / f).exists() for f in REPORT_FILES):
        return None
    if product_id is not None:
        meta_file = folder / "meta.json"
        saved = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        if saved.get("product_name") != _product_name(product_id):
            return None
    reports = {f: (folder / f).read_text(encoding="utf-8") for f in REPORT_FILES}
    meta_file = folder / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    return reports, meta
