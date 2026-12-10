"""DataPilot UI.   Run:  streamlit run ui/streamlit_app.py   (the API must be running)"""
from __future__ import annotations

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="DataPilot - Agentic Data Scientist", page_icon="🧭", layout="wide")

DEFAULT_API = os.getenv("API_URL", "http://localhost:8000").strip().rstrip("/")
if not DEFAULT_API.startswith(("http://", "https://")):
    DEFAULT_API = f"https://{DEFAULT_API}"

st.session_state.setdefault("api_url", DEFAULT_API)
st.session_state.setdefault("workspace", None)
st.session_state.setdefault("messages", [])


# ----------------------------------------------------------------------------- API helpers
def call_api(method: str, path: str, **kwargs):
    """Return (ok, payload). payload is JSON on success, an error string otherwise."""
    url = st.session_state["api_url"].rstrip("/") + path
    try:
        response = requests.request(method, url, timeout=kwargs.pop("timeout", 300), **kwargs)
    except requests.exceptions.ConnectionError:
        return False, f"Cannot reach the API at {st.session_state['api_url']}. Is `uvicorn app.api:app` running?"
    except requests.exceptions.Timeout:
        return False, "The request timed out."
    try:
        data = response.json()
    except ValueError:
        return False, f"Unexpected response ({response.status_code}): {response.text[:200]}"
    if response.status_code >= 400:
        detail = data.get("detail", data) if isinstance(data, dict) else data
        if isinstance(detail, list):  # FastAPI validation errors
            detail = "; ".join(str(d.get("msg", d)) for d in detail)
        return False, str(detail)
    return True, data


def set_workspace(summary: dict) -> None:
    st.session_state["workspace"] = summary
    st.session_state["messages"] = []


# ----------------------------------------------------------------------------- rendering
def render_chart(result: dict) -> None:
    spec, columns, rows = result.get("chart"), result.get("columns", []), result.get("rows", [])
    if not spec or not rows:
        return
    df = pd.DataFrame(rows, columns=columns)
    x, y = spec["x"], spec["y"]
    if spec["type"] == "bar":
        chart = alt.Chart(df).mark_bar().encode(
            x=alt.X(field=x, type="nominal", sort=None), y=alt.Y(field=y, type="quantitative"), tooltip=columns
        )
    elif spec["type"] == "line":
        parsed = pd.to_datetime(df[x], errors="coerce")
        if parsed.notna().all():
            df[x] = parsed
            x_enc = alt.X(field=x, type="temporal")
        else:
            x_enc = alt.X(field=x, type="ordinal", sort=None)
        chart = alt.Chart(df).mark_line(point=True).encode(x=x_enc, y=alt.Y(field=y, type="quantitative"), tooltip=columns)
    elif spec["type"] == "pie":
        chart = alt.Chart(df).mark_arc().encode(
            theta=alt.Theta(field=y, type="quantitative"),
            color=alt.Color(field=x, type="nominal"),
            tooltip=columns,
        )
    else:
        chart = alt.Chart(df).mark_circle(size=60).encode(
            x=alt.X(field=x, type="quantitative"), y=alt.Y(field=y, type="quantitative"), tooltip=columns
        )
    st.altair_chart(chart.properties(title=spec.get("title", "")))


def render_ml(report: dict) -> None:
    st.markdown(f"**Task:** {report['task']} · **target:** `{report['target']}` · **table:** `{report['table']}` · "
                f"**rows used:** {report['n_rows']:,} · **features:** {report['n_features']}")
    metric = report["metric"]
    st.markdown(f"**Model leaderboard** (cross-validated {metric}, {'higher' if report['higher_is_better'] else 'lower'} is better)")
    board = pd.DataFrame(report["leaderboard"])
    cols = ["model"] + [c for c in board.columns if c.startswith("cv_") and c != "cv_primary"] + ["seconds"]
    st.dataframe(board[cols])
    st.markdown(f"**Winner: {report['best_model']}** — held-out test metrics:")
    simple = {k: v for k, v in report["holdout"].items() if isinstance(v, (int, float))}
    st.dataframe(pd.DataFrame([simple]))
    if report.get("importances"):
        imp = pd.DataFrame(report["importances"])
        st.markdown("**What drives the prediction** (permutation importance on held-out data)")
        st.altair_chart(
            alt.Chart(imp).mark_bar().encode(
                x=alt.X(field="importance", type="quantitative"),
                y=alt.Y(field="feature", type="nominal", sort="-x"),
                tooltip=["feature", "importance", "std"],
            )
        )
    for w in report.get("warnings", []):
        st.warning(w)
    if report.get("dropped_columns"):
        with st.expander("Columns not used (and why)"):
            st.dataframe(pd.DataFrame(report["dropped_columns"]))
    if report.get("model_path"):
        st.caption(f"Model saved to `{report['model_path']}`")


def render_result(result: dict, idx: int, question: str) -> None:
    st.markdown(result["answer"])
    meta = []
    if result.get("confidence"):
        meta.append(f"confidence: {result['confidence']}")
    if result.get("sql_attempts", 0) > 1:
        meta.append(f"self-repaired ({result['sql_attempts']} attempts)")
    meta.append(f"{result.get('latency_s', 0)}s")
    st.caption(" · ".join(meta))
    if result.get("needs_review"):
        st.warning("Low confidence — please review before relying on this answer.")
    if result.get("sql"):
        with st.expander("SQL"):
            st.code(result["sql"], language="sql")
    if result.get("rows"):
        df = pd.DataFrame(result["rows"], columns=result["columns"])
        st.dataframe(df)
        if result.get("truncated"):
            st.caption("Result truncated to the row limit.")
        render_chart(result)
    if result.get("ml_report"):
        render_ml(result["ml_report"])
    if result.get("trace"):
        with st.expander("Agent trace"):
            for step in result["trace"]:
                st.write("• " + step)
    if result.get("sql") and result.get("status") == "ok":
        c1, c2, _ = st.columns([1, 1, 6])
        wid = st.session_state["workspace"]["workspace_id"]
        if c1.button("👍 Correct", key=f"up_{idx}"):
            ok, data = call_api("POST", f"/workspaces/{wid}/feedback",
                                json={"question": question, "sql": result["sql"], "helpful": True})
            st.toast("Saved — I'll use this as an example next time." if ok else str(data))
        if c2.button("👎 Wrong", key=f"down_{idx}"):
            ok, data = call_api("POST", f"/workspaces/{wid}/feedback",
                                json={"question": question, "sql": result["sql"], "helpful": False})
            st.toast("Thanks, noted." if ok else str(data))


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🧭 DataPilot")
    st.caption("Agentic data scientist: SQL, charts and ML from plain English.")
    st.session_state["api_url"] = st.text_input("API URL", st.session_state["api_url"])

    st.subheader("1. Load data")
    if st.button("Use sample data (SaaS churn)"):
        with st.spinner("Creating sample workspace (first run downloads the embedding model)..."):
            ok, data = call_api("POST", "/workspaces/sample")
        if ok:
            set_workspace(data)
        else:
            st.error(data)

    uploads = st.file_uploader("Or upload CSV / Excel / SQLite", type=["csv", "xlsx", "xls", "sqlite", "sqlite3", "db"],
                               accept_multiple_files=True)
    name = st.text_input("Workspace name (optional)")
    if st.button("Create workspace", disabled=not uploads):
        files = [("files", (u.name, u.getvalue())) for u in uploads]
        with st.spinner("Loading and profiling your data..."):
            ok, data = call_api("POST", "/workspaces", files=files, data={"name": name} if name else None)
        if ok:
            set_workspace(data)
        else:
            st.error(data)

    ws = st.session_state["workspace"]
    if ws:
        st.divider()
        st.subheader("2. Add business context")
        st.caption("Upload a data dictionary or KPI definitions; the agent retrieves them when writing SQL.")
        docs = st.file_uploader("TXT / MD / PDF", type=["txt", "md", "pdf"], accept_multiple_files=True, key="docs")
        if st.button("Add to knowledge base", disabled=not docs):
            files = [("files", (d.name, d.getvalue())) for d in docs]
            ok, data = call_api("POST", f"/workspaces/{ws['workspace_id']}/docs", files=files)
            if ok:
                st.success(f"Indexed {data['chunks_added']} chunk(s).")
                ok2, summary = call_api("GET", f"/workspaces/{ws['workspace_id']}")
                if ok2:
                    st.session_state["workspace"] = summary
            else:
                st.error(data)
        k = ws["knowledge"]
        st.caption(f"Knowledge: {k['schema_cards']} schema cards · {k['glossary_chunks']} doc chunks · "
                   f"{k['verified_examples']} verified examples")

# ----------------------------------------------------------------------------- main area
ws = st.session_state["workspace"]
if not ws:
    st.title("🧭 DataPilot")
    st.markdown(
        "Upload your tables (or use the sample data) and ask questions like:\n"
        "- *Which plan has the highest churn rate?*\n"
        "- *Show monthly revenue for 2024*\n"
        "- *Predict which customers will churn and tell me what drives it*"
    )
    st.stop()

st.title(ws["name"])
chat_tab, data_tab = st.tabs(["💬 Ask", "🗂️ Data"])

with data_tab:
    for table in ws["tables"]:
        with st.expander(f"{table['name']} — {table['n_rows']:,} rows, {len(table['columns'])} columns"):
            st.dataframe(pd.DataFrame(table["columns"]))
            ok, preview = call_api("GET", f"/workspaces/{ws['workspace_id']}/preview/{table['name']}?rows=8")
            if ok:
                st.dataframe(pd.DataFrame(preview["rows"], columns=preview["columns"]))

with chat_tab:
    if not st.session_state["messages"]:
        st.info("Ask a question below. Try: *Which plan has the highest churn rate?* or *Predict churn*.")
    for i, msg in enumerate(st.session_state["messages"]):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            elif msg.get("result"):
                render_result(msg["result"], i, msg.get("question", ""))
            else:
                st.error(msg["content"])

    prompt = st.chat_input("Ask about your data...")
    if prompt:
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["messages"][-6:]
            if m.get("content")
        ]
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking: retrieving context, writing SQL / training models..."):
                ok, data = call_api("POST", f"/workspaces/{ws['workspace_id']}/ask",
                                    json={"question": prompt, "history": history})
        if ok:
            st.session_state["messages"].append(
                {"role": "assistant", "content": data["answer"], "result": data, "question": prompt}
            )
        else:
            st.session_state["messages"].append({"role": "assistant", "content": data})
        st.rerun()
