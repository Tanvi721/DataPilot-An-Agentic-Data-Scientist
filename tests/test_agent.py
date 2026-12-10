import sqlite3

import pandas as pd
import pytest

from app.llm import LLMConfigError

GOOD_SQL = "SELECT region, COUNT(*) AS customers FROM customers GROUP BY region ORDER BY customers DESC"


def agent_for(manager, wid):
    return manager.get(wid)[2]


def test_analytics_happy_path(manager, fake_llm, sample_workspace_id):
    fake_llm.sql_queue = [GOOD_SQL]
    result = agent_for(manager, sample_workspace_id).ask("How many customers per region?")
    assert result["intent"] == "analytics" and result["status"] == "ok"
    assert result["row_count"] == 4 and result["columns"] == ["region", "customers"]
    assert result["sql"] == GOOD_SQL
    assert result["chart"]["type"] == "bar"
    assert result["confidence"] == "high" and not result["needs_review"]
    assert result["answer"] == "Fake summary of the result."
    assert fake_llm.tasks == ["ROUTE", "SQL", "SUMMARIZE"]
    assert result["trace"][0].startswith("route")


def test_explicit_pie_chart_request_returns_pie_spec(manager, fake_llm, sample_workspace_id):
    fake_llm.sql_queue = [GOOD_SQL]
    result = agent_for(manager, sample_workspace_id).ask("Create a pie chart of customer counts by region.")

    assert result["chart"]["type"] == "pie"
    assert result["chart"]["x"] == "region"
    assert result["chart"]["y"] == "customers"


def test_sql_error_is_repaired(manager, fake_llm, sample_workspace_id):
    fake_llm.sql_queue = ["SELECT regionn FROM customers", GOOD_SQL]
    result = agent_for(manager, sample_workspace_id).ask("customers per region")
    assert result["status"] == "ok" and result["sql_attempts"] == 2
    assert result["confidence"] == "medium"
    assert "REPAIR_SQL" in fake_llm.tasks
    assert "no such column" in fake_llm.prompts["REPAIR_SQL"]
    assert any("repair_sql" in t for t in result["trace"])


def test_write_statements_are_rejected_and_data_survives(manager, fake_llm, sample_workspace_id):
    fake_llm.sql_queue = ["DELETE FROM customers", "SELECT COUNT(*) AS n FROM customers"]
    result = agent_for(manager, sample_workspace_id).ask("delete everyone")
    assert result["status"] == "ok" and result["rows"] == [[3000]]
    assert "safety check" in fake_llm.prompts["REPAIR_SQL"]
    ws = manager.get(sample_workspace_id)[0]
    assert ws.run_query("SELECT COUNT(*) FROM customers").rows[0][0] == 3000


def test_empty_result_gets_a_second_look(manager, fake_llm, sample_workspace_id):
    fake_llm.sql_queue = [
        "SELECT region FROM customers WHERE region = 'north-ish'",
        "SELECT DISTINCT region FROM customers WHERE region = 'North'",
    ]
    result = agent_for(manager, sample_workspace_id).ask("customers in the north")
    assert result["row_count"] == 1 and result["sql_attempts"] == 2
    assert "ZERO rows" in fake_llm.prompts["REPAIR_SQL"]


def test_genuinely_empty_result_is_reported_not_looped(manager, fake_llm, sample_workspace_id):
    fake_llm.sql_queue = ["SELECT * FROM customers WHERE age > 500", "SELECT * FROM customers WHERE age > 500"]
    result = agent_for(manager, sample_workspace_id).ask("customers older than 500")
    assert result["status"] == "ok" and result["row_count"] == 0 and result["sql_attempts"] == 2
    assert result["confidence"] == "medium"


def test_gives_up_after_max_attempts(manager, fake_llm, sample_workspace_id):
    fake_llm.sql_queue = ["SELECT nope FROM nowhere"] * 10
    result = agent_for(manager, sample_workspace_id).ask("something impossible")
    assert result["status"] == "failed" and result["needs_review"] and result["confidence"] == "low"
    assert result["sql_attempts"] == manager.settings.sql_max_attempts
    assert "couldn't produce a working query" in result["answer"]


def test_out_of_scope_is_declined_without_retrieval(manager, fake_llm, sample_workspace_id):
    fake_llm.intent = "out_of_scope"
    result = agent_for(manager, sample_workspace_id).ask("tell me a joke")
    assert result["status"] == "out_of_scope" and fake_llm.tasks == ["ROUTE"]


def test_unknown_intent_falls_back_to_analytics(manager, fake_llm, sample_workspace_id):
    fake_llm.intent = "banana"
    result = agent_for(manager, sample_workspace_id).ask("how many customers")
    assert result["intent"] == "analytics" and result["status"] == "ok"


def test_dataset_info(manager, fake_llm, sample_workspace_id):
    fake_llm.intent = "dataset_info"
    result = agent_for(manager, sample_workspace_id).ask("what tables do I have?")
    assert result["answer"] == "Fake dataset description." and result["sql"] is None
    assert "TABLE customers" in fake_llm.prompts["DESCRIBE"]


def test_predictive_branch_trains_and_explains(manager, fake_llm, sample_workspace_id):
    fake_llm.intent = "predictive"
    result = agent_for(manager, sample_workspace_id).ask("predict which customers will churn")
    report = result["ml_report"]
    assert result["status"] == "ok" and result["answer"] == "Fake model explanation."
    assert report["target"] == "churned" and report["holdout"]["roc_auc"] > 0.6
    assert report["model_path"].endswith(".joblib")
    assert "ML_EXPLAIN" in fake_llm.tasks


def test_predictive_with_unknown_target_asks_for_clarification(manager, fake_llm, sample_workspace_id):
    fake_llm.intent = "predictive"
    fake_llm.ml_plan = {"table": "customers", "target": "does_not_exist"}
    result = agent_for(manager, sample_workspace_id).ask("predict the weather")
    assert result["status"] == "needs_clarification" and result["ml_report"] is None
    assert "Tables:" in result["answer"]


def test_predictive_resolves_target_in_other_table_and_case(manager, fake_llm, sample_workspace_id):
    fake_llm.intent = "predictive"
    fake_llm.ml_plan = {"table": "orders", "target": "CHURNED", "task": "banana", "exclude": ["customer_id", "ghost"]}
    result = agent_for(manager, sample_workspace_id).ask("predict churn")
    assert result["ml_report"]["table"] == "customers"
    assert result["ml_report"]["task"] == "classification"


def test_ml_failure_is_reported_not_raised(manager, fake_llm, sample_workspace_id):
    fake_llm.intent = "predictive"
    fake_llm.ml_plan = {"table": "customers", "target": "region", "task": "regression"}
    result = agent_for(manager, sample_workspace_id).ask("predict region as a number")
    assert result["status"] == "failed" and "couldn't train" in result["answer"]


def test_llm_failure_in_summary_degrades_gracefully(manager, fake_llm, sample_workspace_id):
    fake_llm.sql_queue = [GOOD_SQL]
    fake_llm.fail_tasks = {"SUMMARIZE"}
    result = agent_for(manager, sample_workspace_id).ask("customers per region")
    assert result["status"] == "ok" and "4 row" in result["answer"]
    assert any("fallback" in t for t in result["trace"])


def test_missing_api_key_surfaces_as_config_error(manager, sample_workspace_id):
    def broken(prompt):
        raise LLMConfigError("no key")

    agent = agent_for(manager, sample_workspace_id)
    agent.llm = broken
    with pytest.raises(LLMConfigError):
        agent.ask("anything")


def test_history_is_used_for_standalone_question(manager, fake_llm, sample_workspace_id):
    fake_llm.sql_queue = [GOOD_SQL]
    history = [{"role": "user", "content": "customers per region"}, {"role": "assistant", "content": "North has most"}]
    agent_for(manager, sample_workspace_id).ask("and in the south?", history)
    assert "customers per region" in fake_llm.prompts["ROUTE"]


def test_input_validation(manager, sample_workspace_id):
    agent = agent_for(manager, sample_workspace_id)
    with pytest.raises(ValueError):
        agent.ask("   ")


def test_pii_is_masked_before_llm_and_user_see_it(manager, fake_llm, tmp_path):
    csv = tmp_path / "people.csv"
    pd.DataFrame(
        {"name": ["Asha", "Ravi"], "email": ["asha@example.com", "ravi@example.com"], "city": ["Pune", "Nashik"]}
    ).to_csv(csv, index=False)
    wid = manager.create([csv], name="people")["workspace_id"]
    fake_llm.sql_queue = ["SELECT name, email FROM people"]
    result = agent_for(manager, wid).ask("list people with emails")
    assert result["rows"] == [["Asha", "***"], ["Ravi", "***"]]
    assert "asha@example.com" not in fake_llm.prompts["SUMMARIZE"]


def test_large_schema_falls_back_to_retrieved_cards(manager, fake_llm, sample_workspace_id, settings):
    from dataclasses import replace

    agent = agent_for(manager, sample_workspace_id)
    agent.s = replace(settings, schema_full_max_chars=50)
    fake_llm.sql_queue = [GOOD_SQL]
    agent.ask("customers per region")
    assert "Schema too large" in fake_llm.prompts["SQL"] and "TABLE customers" not in fake_llm.prompts["SQL"]
