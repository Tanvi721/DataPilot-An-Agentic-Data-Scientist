"""Ask the agent from the terminal.

    python -m scripts.ask "How many customers churned in each region?"          # uses the sample data
    python -m scripts.ask --workspace <id> "Which plan has the highest churn?"
    python -m scripts.ask "Predict which customers will churn"
"""
from __future__ import annotations

import argparse

import pandas as pd

from app.pipeline import WorkspaceManager


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--workspace", help="Existing workspace id (default: create the sample workspace)")
    args = parser.parse_args()

    manager = WorkspaceManager()
    wid = args.workspace or manager.create_sample()["workspace_id"]
    result = manager.get(wid)[2].ask(args.question)

    print(f"\n{result['answer']}\n")
    if result["sql"]:
        print("SQL:\n" + result["sql"] + "\n")
    if result["rows"]:
        print(pd.DataFrame(result["rows"], columns=result["columns"]).head(20).to_string(index=False) + "\n")
    if result["ml_report"]:
        report = result["ml_report"]
        print(f"Model: {report['best_model']}  holdout: {report['holdout']}")
        for row in report["leaderboard"]:
            print(f"  {row['model']:<34} cv_{report['metric']} = {row['cv_primary']}")
        print("Top drivers:", ", ".join(i["feature"] for i in report["importances"][:5]), "\n")
    print("Trace:", " | ".join(result["trace"]))
    print(f"(workspace {wid}, {result['latency_s']}s)")


if __name__ == "__main__":
    main()
