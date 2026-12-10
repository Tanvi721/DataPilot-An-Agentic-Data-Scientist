import numpy as np
import pandas as pd
import pytest

from app.automl import AutoMLError, detect_task, run_automl
from app.datastore import Workspace
from scripts.make_sample_data import generate


@pytest.fixture(scope="module")
def customers(tmp_path_factory):
    root = tmp_path_factory.mktemp("automl")
    ws = Workspace.create(root / "ws", "w", "demo")
    ws.load_files(generate(root / "s", n_customers=1500))
    return ws.read_table("customers"), ws.read_table("orders")


def test_detect_task():
    assert detect_task(pd.Series([0, 1, 0, 1])) == "classification"
    assert detect_task(pd.Series(["a", "b", "c"])) == "classification"
    assert detect_task(pd.Series(np.linspace(0, 100, 200))) == "regression"
    assert detect_task(pd.Series([1, 2, 3, 1, 2, 3])) == "classification"


def test_classification_beats_baseline_and_saves_model(customers, tmp_path):
    df, _ = customers
    res = run_automl(df, "churned", table="customers", models_dir=tmp_path, seed=1)
    assert res.task == "classification" and res.metric == "roc_auc"
    base = next(r for r in res.leaderboard if r["is_baseline"])
    best = next(r for r in res.leaderboard if r["model"] == res.best_model)
    assert best["cv_primary"] > base["cv_primary"] + 0.1
    assert res.holdout["roc_auc"] > 0.65
    assert len(res.holdout["confusion_matrix"]) == 2
    assert res.importances and res.importances[0]["feature"] in {"support_tickets", "logins_per_month", "plan", "tenure_months"}
    assert any(d["column"] == "customer_id" for d in res.dropped_columns)
    assert res.model_path and (tmp_path / "customers_churned.joblib").exists()
    # to_dict must be JSON-friendly
    import json

    json.dumps(res.to_dict())


def test_saved_model_can_score_raw_rows(customers, tmp_path):
    from app.automl import predict_with_bundle

    df, _ = customers
    res = run_automl(df, "churned", table="customers", models_dir=tmp_path)
    scored = predict_with_bundle(res.model_path, df.head(50))
    assert list(scored.columns) == ["prediction", "probability"] and len(scored) == 50
    assert set(scored["prediction"]) <= {"0", "1"}
    assert scored["probability"].between(0, 1).all()
    # high-risk customers (many tickets, few logins, Basic plan) should score above low-risk ones
    risky = df.head(1).assign(support_tickets=7, logins_per_month=0, plan="Basic", tenure_months=1)
    safe = df.head(1).assign(support_tickets=0, logins_per_month=30, plan="Enterprise", tenure_months=36)
    assert predict_with_bundle(res.model_path, risky)["probability"].iloc[0] > predict_with_bundle(res.model_path, safe)["probability"].iloc[0]
    with pytest.raises(AutoMLError, match="missing required"):
        predict_with_bundle(res.model_path, df[["age"]])


def test_leakage_and_id_columns_are_removed(customers):
    df, _ = customers
    leaky = df.copy()
    leaky["churn_copy"] = leaky["churned"] * 1.0
    leaky["row_key"] = np.arange(len(leaky))
    res = run_automl(leaky, "churned", table="customers")
    reasons = {d["column"]: d["reason"] for d in res.dropped_columns}
    assert "leakage" in reasons["churn_copy"]
    assert "identifier" in reasons["row_key"]
    assert any("churn_copy" in w for w in res.warnings)


def test_regression(customers):
    _, orders = customers
    res = run_automl(orders, "amount", table="orders", task="regression")
    assert res.task == "regression" and res.metric == "rmse" and not res.higher_is_better
    assert {"rmse", "mae", "r2"} <= set(res.holdout)
    base = next(r for r in res.leaderboard if r["is_baseline"])
    best = next(r for r in res.leaderboard if r["model"] == res.best_model)
    assert best["cv_primary"] <= base["cv_primary"]
    assert res.leaderboard[0]["cv_primary"] <= res.leaderboard[-1]["cv_primary"]  # sorted best -> worst


def test_string_target_multiclass_and_missing_values(customers):
    df, _ = customers
    data = df.copy()
    data.loc[data.sample(frac=0.1, random_state=0).index, "age"] = np.nan
    res = run_automl(data, "plan", table="customers", exclude=["monthly_spend"])
    assert res.task == "classification" and res.metric == "f1_macro"
    assert "monthly_spend" in {d["column"] for d in res.dropped_columns}
    assert set(res.class_balance) == {"Basic", "Pro", "Enterprise"}


def test_helpful_errors(customers):
    df, _ = customers
    with pytest.raises(AutoMLError, match="not found"):
        run_automl(df, "nope")
    with pytest.raises(AutoMLError, match="at least 30"):
        run_automl(df.head(10), "churned")
    with pytest.raises(AutoMLError, match="one distinct"):
        run_automl(df.assign(flag=1), "flag")
    with pytest.raises(AutoMLError, match="not numeric"):
        run_automl(df, "region", task="regression")
    with pytest.raises(AutoMLError, match="classes"):
        run_automl(df.assign(unique_label=[f"c{i}" for i in range(len(df))]), "unique_label")
    with pytest.raises(AutoMLError, match="No usable feature"):
        run_automl(df[["customer_id", "churned"]], "churned")
