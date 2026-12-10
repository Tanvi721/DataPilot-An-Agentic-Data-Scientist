import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.api as api


@pytest.fixture
def client(manager, monkeypatch):
    monkeypatch.setattr(api, "get_manager", lambda: manager)
    return TestClient(api.app)


GOOD_SQL = "SELECT plan, ROUND(AVG(churned), 3) AS churn_rate FROM customers GROUP BY plan"


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm_configured"] is True


def test_sample_workspace_ask_preview_feedback_flow(client, fake_llm):
    created = client.post("/workspaces/sample").json()
    wid = created["workspace_id"]
    assert {t["name"] for t in created["tables"]} == {"customers", "orders", "support_tickets"}
    assert created["knowledge"]["schema_cards"] > 20

    assert client.get(f"/workspaces/{wid}").json()["workspace_id"] == wid
    preview = client.get(f"/workspaces/{wid}/preview/customers?rows=3").json()
    assert len(preview["rows"]) == 3 and "region" in preview["columns"]
    assert client.get(f"/workspaces/{wid}/preview/nope").status_code == 404

    fake_llm.sql_queue = [GOOD_SQL]
    res = client.post(f"/workspaces/{wid}/ask", json={"question": "churn rate by plan", "history": []})
    assert res.status_code == 200
    body = res.json()
    assert body["row_count"] == 3 and body["chart"]["type"] == "bar" and body["sql"] == GOOD_SQL

    fb = client.post(
        f"/workspaces/{wid}/feedback", json={"question": "churn rate by plan", "sql": body["sql"], "helpful": True}
    ).json()
    assert fb["learned_example"] is True
    assert client.get(f"/workspaces/{wid}").json()["knowledge"]["verified_examples"] == 1

    # the learned example now shows up as a few-shot example for similar questions
    fake_llm.sql_queue = [GOOD_SQL]
    client.post(f"/workspaces/{wid}/ask", json={"question": "churn rate by plan please"})
    assert "Verified examples" in fake_llm.prompts["SQL"] and GOOD_SQL in fake_llm.prompts["SQL"]


def test_feedback_rejects_unsafe_sql(client):
    wid = client.post("/workspaces/sample").json()["workspace_id"]
    res = client.post(f"/workspaces/{wid}/feedback", json={"question": "q", "sql": "DROP TABLE customers", "helpful": True})
    assert res.status_code == 400
    ok = client.post(f"/workspaces/{wid}/feedback", json={"question": "q", "sql": "DROP TABLE customers", "helpful": False})
    assert ok.status_code == 200 and ok.json()["learned_example"] is False


def test_upload_csv_workspace_and_glossary(client, tmp_path, fake_llm):
    csv = tmp_path / "Sales Report.csv"
    pd.DataFrame({"Region Name": ["N", "S", "N"], "Revenue": [10, 20, 30]}).to_csv(csv, index=False)
    with csv.open("rb") as fh:
        created = client.post("/workspaces", files=[("files", (csv.name, fh, "text/csv"))], data={"name": "Sales"})
    assert created.status_code == 200
    wid = created.json()["workspace_id"]
    assert created.json()["tables"][0]["name"] == "sales_report"
    assert [c["name"] for c in created.json()["tables"][0]["columns"]] == ["region_name", "revenue"]

    doc = ("Revenue is reported in thousands of rupees. " * 5).encode()
    docs = client.post(f"/workspaces/{wid}/docs", files=[("files", ("glossary.txt", doc, "text/plain"))])
    assert docs.status_code == 200 and docs.json()["chunks_added"] >= 1 and docs.json()["glossary_chunks"] >= 1

    fake_llm.sql_queue = ["SELECT region_name, SUM(revenue) AS total FROM sales_report GROUP BY region_name"]
    res = client.post(f"/workspaces/{wid}/ask", json={"question": "what is revenue"}).json()
    assert "thousands of rupees" in fake_llm.prompts["SQL"]
    assert sorted(map(tuple, res["rows"])) == [("N", 40), ("S", 20)]


def test_error_handling(client):
    assert client.get("/workspaces/doesnotexist").status_code == 404
    assert client.post("/workspaces/doesnotexist/ask", json={"question": "hi"}).status_code == 404
    assert client.post("/workspaces", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))]).status_code == 400
    assert client.post("/workspaces", files=[("files", ("empty.csv", b"", "text/csv"))]).status_code == 400
    bad_csv = b"a,b\n1,2,3,4\n\"unclosed"
    assert client.post("/workspaces", files=[("files", ("bad.csv", bad_csv, "text/csv"))]).status_code in {200, 400}
    wid = client.post("/workspaces/sample").json()["workspace_id"]
    assert client.post(f"/workspaces/{wid}/ask", json={"question": ""}).status_code == 422
    assert client.post(f"/workspaces/{wid}/ask", json={"question": "x" * 3000}).status_code == 422
    assert client.post(f"/workspaces/{wid}/docs", files=[("files", ("a.docx", b"x", "application/zip"))]).status_code == 400


def test_missing_key_and_provider_errors_map_to_http(client, manager):
    from app.llm import LLMConfigError

    wid = client.post("/workspaces/sample").json()["workspace_id"]
    agent = manager.get(wid)[2]

    def no_key(prompt):
        raise LLMConfigError("No LLM API key configured.")

    agent.llm = no_key
    assert client.post(f"/workspaces/{wid}/ask", json={"question": "hello"}).status_code == 503

    def boom(prompt):
        raise ConnectionError("provider down")

    agent.llm = boom
    res = client.post(f"/workspaces/{wid}/ask", json={"question": "hello"})
    assert res.status_code == 502 and "provider down" in res.json()["detail"]


def test_workspace_survives_restart(manager, settings, fake_llm):
    from app.pipeline import WorkspaceManager
    from tests.conftest import FakeEmbedder

    wid = manager.create_sample()["workspace_id"]
    fresh = WorkspaceManager(settings=settings, embedder=FakeEmbedder(), llm=fake_llm)
    summary = fresh.summary(wid)
    assert summary["knowledge"]["schema_cards"] > 20
    fake_llm.sql_queue = ["SELECT COUNT(*) AS n FROM customers"]
    assert fresh.get(wid)[2].ask("how many customers")["rows"] == [[3000]]
