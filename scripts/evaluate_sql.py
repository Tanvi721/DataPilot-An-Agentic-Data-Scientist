"""Execution-accuracy benchmark for the text-to-SQL agent (needs a working LLM key).

    python -m scripts.evaluate_sql                 # runs evals/sql_cases.json on the sample dataset

A case passes when the agent's SQL returns the same values as the gold SQL (column names ignored,
float rounding tolerated, row order ignored unless the case says "ordered": true).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from app.config import ROOT, get_settings
from app.datastore import Workspace
from app.tracking import Tracker


def _norm(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, int) and not isinstance(value, bool):
        return round(float(value), 2)
    return value


def compare_results(gold_rows: list[list], pred_rows: list[list], ordered: bool = False) -> bool:
    gold = [tuple(_norm(v) for v in r) for r in gold_rows]
    pred = [tuple(_norm(v) for v in r) for r in pred_rows]
    if ordered:
        return gold == pred
    return sorted(map(repr, gold)) == sorted(map(repr, pred))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", default=str(ROOT / "evals" / "sql_cases.json"))
    args = parser.parse_args()

    settings = get_settings()
    if not settings.llm_api_key:
        raise SystemExit("Set LLM_API_KEY in .env first (see .env.example).")

    from app.pipeline import WorkspaceManager

    manager = WorkspaceManager(settings=settings)
    print("Creating the sample workspace (first run downloads the embedding model)...")
    wid = manager.create_sample()["workspace_id"]
    ws, _, agent = manager.get(wid)

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    rows_out: list[dict] = []
    for case in cases:
        gold = ws.run_query(case["gold_sql"], row_limit=10_000)
        started = time.perf_counter()
        try:
            result = agent.ask(case["question"])
            passed = (
                result["status"] == "ok"
                and result["sql"] is not None
                and compare_results(
                    gold.rows,
                    ws.run_query(result["sql"], row_limit=10_000).rows,
                    ordered=bool(case.get("ordered")),
                )
            )
            attempts, status = result["sql_attempts"], result["status"]
        except Exception as exc:  # keep going; record the failure
            passed, attempts, status = False, 0, f"error: {type(exc).__name__}"
        rows_out.append(
            {
                "id": case["id"],
                "passed": bool(passed),
                "attempts": attempts,
                "status": status,
                "seconds": round(time.perf_counter() - started, 2),
            }
        )
        print(f"{'PASS' if passed else 'FAIL'}  {case['id']:<30} attempts={attempts} {rows_out[-1]['seconds']}s")

    n = len(rows_out)
    accuracy = sum(r["passed"] for r in rows_out) / n
    first_try = sum(r["passed"] and r["attempts"] == 1 for r in rows_out) / n
    avg_latency = sum(r["seconds"] for r in rows_out) / n
    summary = {
        "model": settings.llm_model,
        "cases": n,
        "execution_accuracy": round(accuracy, 3),
        "first_attempt_accuracy": round(first_try, 3),
        "avg_latency_s": round(avg_latency, 2),
    }
    print("\n" + json.dumps(summary, indent=2))

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "sql_eval.json").write_text(
        json.dumps({"summary": summary, "cases": rows_out}, indent=2), encoding="utf-8"
    )
    md = [
        f"# Text-to-SQL evaluation ({settings.llm_model})",
        "",
        f"- Execution accuracy: **{accuracy:.0%}** ({sum(r['passed'] for r in rows_out)}/{n})",
        f"- Correct on the first attempt (no self-repair needed): **{first_try:.0%}**",
        f"- Average latency: {avg_latency:.1f}s",
        "",
        "| Case | Result | Attempts | Seconds |",
        "|---|---|---|---|",
    ] + [f"| {r['id']} | {'PASS' if r['passed'] else 'FAIL'} | {r['attempts']} | {r['seconds']} |" for r in rows_out]
    (settings.reports_dir / "sql_eval.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nReport written to {settings.reports_dir / 'sql_eval.md'}")

    tracker = Tracker("datapilot-sql-eval", run_name=settings.llm_model)
    tracker.log_params({"model": settings.llm_model, "cases": n})
    tracker.log_metrics(
        {"execution_accuracy": accuracy, "first_attempt_accuracy": first_try, "avg_latency_s": avg_latency}
    )
    tracker.end()


if __name__ == "__main__":
    main()
