"""Train and compare models on a CSV without any LLM (handy for demos and debugging).

    python -m scripts.train --csv data/sample/customers.csv --target churned
    python -m scripts.train --csv data/sample/orders.csv --target amount --task regression
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from app.automl import run_automl
from app.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--task", choices=["classification", "regression"])
    parser.add_argument("--exclude", nargs="*", default=[])
    args = parser.parse_args()

    s = get_settings()
    result = run_automl(
        pd.read_csv(args.csv),
        args.target,
        table=args.csv.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0],
        task=args.task,
        exclude=set(args.exclude),
        seed=s.random_seed,
        cv_folds=s.automl_cv_folds,
        max_rows=s.automl_max_rows,
        use_torch=s.use_torch,
        models_dir=s.models_dir,
    )
    print(json.dumps(result.to_dict(), indent=2, default=str))


if __name__ == "__main__":
    main()
