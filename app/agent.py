"""The LangGraph agent.

                      +--> retrieve --> write_sql --> run_sql --(error / empty)--> repair_sql -+
   question --> route |                                  |  ^_________________________________|
                      |                                  v
                      |                              summarize --> END         (analytics)
                      +--> retrieve --> plan_ml --> run_ml --> explain_ml      (predictive)
                      +--> retrieve --> describe                               (dataset_info)
                      +--> decline                                             (out_of_scope)
"""
from __future__ import annotations

import logging
import re
import sqlite3
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.automl import AutoMLError, run_automl
from app.charts import suggest_chart
from app.config import Settings
from app.datastore import Workspace
from app.knowledge import KnowledgeBase
from app.llm import LLMCall, LLMConfigError
from app.privacy import mask_rows
from app.prompts import (
    describe_prompt,
    ml_explain_prompt,
    ml_plan_prompt,
    repair_prompt,
    route_prompt,
    sql_prompt,
    summarize_prompt,
)
from app.sql_guard import SQLGuardError, extract_sql, validate_sql
from app.tracking import Tracker
from app.utils import extract_json

logger = logging.getLogger(__name__)

INTENTS = {"analytics", "predictive", "dataset_info", "out_of_scope"}

EMPTY_RESULT_HINT = (
    "The query executed but returned ZERO rows. Re-check filter values against the exact sample values "
    "in the schema (spelling and case), date ranges and join conditions, then rewrite it. "
    "If zero rows really is the correct answer, return the same query."
)


class AgentState(TypedDict, total=False):
    question: str
    history: list
    standalone_question: str
    intent: str
    context: str
    sql: str
    ok_sql: str
    sql_error: str
    sql_attempts: int
    empty_retried: bool
    columns: list
    rows: list
    row_count: int
    truncated: bool
    chart: dict
    ml_plan: dict
    ml_report: dict
    answer: str
    status: str
    needs_review: bool
    trace: list


def _match(name: str, options: list[str]) -> str | None:
    lowered = {o.lower(): o for o in options}
    return lowered.get(str(name).strip().lower())


def deterministic_ml_summary(report: dict) -> str:
    metric = report.get("metric", "")
    best = report.get("best_model", "?")
    hold = report.get("holdout", {})
    value = hold.get(metric, hold.get("roc_auc_ovr"))
    base = next((r for r in report.get("leaderboard", []) if r.get("is_baseline")), None)
    parts = [f"Best model for predicting '{report.get('target')}': {best}."]
    if value is not None:
        parts.append(f"Held-out {metric}: {value}.")
    if base:
        parts.append(f"The naive baseline scored {base['cv_primary']} in cross-validation.")
    top = [i["feature"] for i in report.get("importances", [])[:3]]
    if top:
        parts.append("Top drivers: " + ", ".join(top) + ".")
    return " ".join(parts)


class DataAgent:
    def __init__(self, workspace: Workspace, kb: KnowledgeBase, llm: LLMCall, settings: Settings) -> None:
        self.ws = workspace
        self.kb = kb
        self.llm = llm
        self.s = settings
        self.graph = self._build_graph()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _t(state: AgentState, message: str) -> list[str]:
        return list(state.get("trace", [])) + [message]

    def _schema_for_prompt(self) -> str:
        full = self.ws.schema_text()
        if len(full) <= self.s.schema_full_max_chars:
            return full
        names = ", ".join(self.ws.table_names())
        return f"(Schema too large to list in full. Tables: {names}. Use the relevant schema notes below.)"

    # ------------------------------------------------------------------ nodes
    def route(self, state: AgentState) -> dict:
        question = state["question"]
        raw = self.llm(route_prompt(question, self.ws.table_names(), state.get("history")))
        data = extract_json(raw) or {}
        intent = str(data.get("intent", "")).strip().lower()
        if intent not in INTENTS:
            intent = "analytics"
        standalone = str(data.get("standalone_question") or "").strip() or question
        return {
            "intent": intent,
            "standalone_question": standalone,
            "trace": self._t(state, f"route: intent={intent}"),
        }

    def after_route(self, state: AgentState) -> str:
        return "decline" if state["intent"] == "out_of_scope" else "retrieve"

    def decline(self, state: AgentState) -> dict:
        return {
            "answer": (
                "I analyse the data you've uploaded: ask about totals, trends, rankings, segments, or ask me to "
                "predict an outcome (for example, 'which customers are likely to churn?')."
            ),
            "status": "out_of_scope",
            "trace": self._t(state, "decline: out of scope"),
        }

    def retrieve(self, state: AgentState) -> dict:
        retrieved = self.kb.retrieve(state["standalone_question"], k=self.s.retrieve_k)
        counts = {k: len(v) for k, v in retrieved.items()}
        return {
            "context": self.kb.format_context(retrieved),
            "trace": self._t(state, f"retrieve: {counts}"),
        }

    def after_retrieve(self, state: AgentState) -> str:
        return {"analytics": "write_sql", "predictive": "plan_ml", "dataset_info": "describe"}[state["intent"]]

    # ---- analytics branch
    def write_sql(self, state: AgentState) -> dict:
        raw = self.llm(sql_prompt(state["standalone_question"], self._schema_for_prompt(), state["context"]))
        return {
            "sql": extract_sql(raw),
            "sql_attempts": state.get("sql_attempts", 0) + 1,
            "sql_error": "",
            "trace": self._t(state, "write_sql: generated query"),
        }

    def run_sql(self, state: AgentState) -> dict:
        sql = state.get("sql", "")
        attempts = state.get("sql_attempts", 0)
        try:
            cleaned = validate_sql(sql)
            result = self.ws.run_query(cleaned, self.s.sql_row_limit, self.s.sql_timeout_s)
        except SQLGuardError as exc:
            error = f"Rejected by the safety check: {exc}"
        except sqlite3.Error as exc:
            error = f"SQLite error: {exc}"
        else:
            rows = mask_rows(result.columns, result.rows) if self.s.mask_pii else result.rows
            update: dict[str, Any] = {
                "sql": cleaned,
                "ok_sql": cleaned,
                "columns": result.columns,
                "rows": rows,
                "row_count": len(rows),
                "truncated": result.truncated,
                "sql_error": "",
            }
            if not rows and not state.get("empty_retried") and attempts < self.s.sql_max_attempts:
                update["sql_error"] = EMPTY_RESULT_HINT
                update["empty_retried"] = True
                update["trace"] = self._t(state, "run_sql: 0 rows -> asking for a second look")
            else:
                update["trace"] = self._t(state, f"run_sql: {len(rows)} rows")
            return update
        return {"sql_error": error, "trace": self._t(state, f"run_sql: failed ({error[:140]})")}

    def after_run_sql(self, state: AgentState) -> str:
        if state.get("sql_error"):
            if state.get("sql_attempts", 0) < self.s.sql_max_attempts:
                return "repair_sql"
            return "summarize" if state.get("ok_sql") else "fail"
        return "summarize"

    def repair_sql(self, state: AgentState) -> dict:
        raw = self.llm(
            repair_prompt(
                state["standalone_question"],
                self._schema_for_prompt(),
                state["context"],
                state.get("sql", ""),
                state["sql_error"],
            )
        )
        attempts = state.get("sql_attempts", 0) + 1
        return {
            "sql": extract_sql(raw),
            "sql_attempts": attempts,
            "trace": self._t(state, f"repair_sql: attempt {attempts}"),
        }

    def summarize(self, state: AgentState) -> dict:
        sql = state.get("ok_sql") or state.get("sql", "")
        columns, rows = state.get("columns", []), state.get("rows", [])
        row_count, truncated = state.get("row_count", 0), state.get("truncated", False)
        trace = self._t(state, "summarize")
        try:
            answer = self.llm(
                summarize_prompt(state["standalone_question"], sql, columns, rows, row_count, truncated)
            ).strip()
        except LLMConfigError:
            raise
        except Exception as exc:
            logger.warning("Summarisation failed: %s", exc)
            answer = ""
            trace.append(f"summarize: LLM failed ({type(exc).__name__}); used fallback text")
        if not answer:
            answer = (
                f"The query returned {row_count} row(s)."
                if row_count
                else "No rows matched your question."
            )
        return {
            "answer": answer,
            "chart": suggest_chart(columns, rows, state.get("standalone_question", "")),
            "status": "ok",
            "trace": trace,
        }

    def fail(self, state: AgentState) -> dict:
        attempts = state.get("sql_attempts", 0)
        return {
            "answer": (
                f"I couldn't produce a working query after {attempts} attempt(s). "
                f"Last problem: {state.get('sql_error', 'unknown')}. "
                "Try rephrasing, or mention the table and columns you care about."
            ),
            "status": "failed",
            "needs_review": True,
            "trace": self._t(state, "fail: gave up"),
        }

    # ---- predictive branch
    def plan_ml(self, state: AgentState) -> dict:
        raw = self.llm(ml_plan_prompt(state["standalone_question"], self._schema_for_prompt(), state["context"]))
        data = extract_json(raw) or {}
        schema = {t.name: [c.name for c in t.columns] for t in self.ws.schema()}
        tables = list(schema)

        target_raw = str(data.get("target", "")).strip()
        table = _match(str(data.get("table", "")), tables)
        target = _match(target_raw, schema[table]) if table else None
        if target is None and target_raw:  # the model may have named the wrong table
            for name, cols in schema.items():
                hit = _match(target_raw, cols)
                if hit:
                    table, target = name, hit
                    break
        if not table or not target:
            return {
                "answer": (
                    "I couldn't tell which column to predict. Name the table and the outcome column, e.g. "
                    f"'predict churned in customers'. Tables: {', '.join(tables)}."
                ),
                "status": "needs_clarification",
                "trace": self._t(state, "plan_ml: could not resolve table/target"),
            }
        exclude_raw = data.get("exclude") if isinstance(data.get("exclude"), list) else []
        exclude = [m for e in exclude_raw if isinstance(e, str) and (m := _match(e, schema[table]))]
        task = str(data.get("task", "")).lower()
        plan = {"table": table, "target": target, "task": task if task in {"classification", "regression"} else None, "exclude": exclude}
        return {"ml_plan": plan, "trace": self._t(state, f"plan_ml: {table}.{target} ({plan['task'] or 'auto'})")}

    def after_plan_ml(self, state: AgentState) -> str:
        return "run_ml" if state.get("ml_plan") else "end"

    def run_ml(self, state: AgentState) -> dict:
        plan = state["ml_plan"]
        trace = self._t(state, "run_ml: training candidate models")
        try:
            df = self.ws.read_table(plan["table"])
            result = run_automl(
                df,
                plan["target"],
                table=plan["table"],
                task=plan["task"],
                exclude=set(plan["exclude"]),
                seed=self.s.random_seed,
                cv_folds=self.s.automl_cv_folds,
                max_rows=self.s.automl_max_rows,
                use_torch=self.s.use_torch,
                models_dir=self.s.models_dir,
                model_tag=f"{self.ws.id}_{plan['table']}_{plan['target']}",
            )
        except AutoMLError as exc:
            return {
                "answer": f"I couldn't train a model: {exc}",
                "status": "failed",
                "needs_review": True,
                "trace": trace + [f"run_ml: {exc}"],
            }
        except Exception as exc:  # never crash the API because of one bad dataset
            logger.exception("AutoML failed")
            return {
                "answer": f"Model training failed unexpectedly ({type(exc).__name__}: {exc}).",
                "status": "failed",
                "needs_review": True,
                "trace": trace + [f"run_ml: unexpected {type(exc).__name__}"],
            }
        report = result.to_dict()
        self._track(report)
        return {"ml_report": report, "trace": trace + [f"run_ml: best={result.best_model}"]}

    def after_run_ml(self, state: AgentState) -> str:
        return "explain_ml" if state.get("ml_report") else "end"

    def explain_ml(self, state: AgentState) -> dict:
        report = state["ml_report"]
        trace = self._t(state, "explain_ml")
        try:
            answer = self.llm(ml_explain_prompt(state["standalone_question"], report)).strip()
        except LLMConfigError:
            raise
        except Exception as exc:
            logger.warning("ML explanation failed: %s", exc)
            answer, trace = "", trace + [f"explain_ml: LLM failed ({type(exc).__name__}); used fallback text"]
        return {
            "answer": answer or deterministic_ml_summary(report),
            "status": "ok",
            "trace": trace,
        }

    def _track(self, report: dict) -> None:
        if not self.s.enable_mlflow:
            return
        try:
            tracker = Tracker("datapilot-automl", run_name=f"{report['table']}.{report['target']}")
            tracker.log_params(
                {k: report[k] for k in ("table", "target", "task", "n_rows", "n_features", "best_model", "metric")}
            )
            tracker.log_metrics({f"holdout_{k}": v for k, v in report["holdout"].items() if isinstance(v, float)})
            for row in report["leaderboard"]:
                label = re.sub(r"[^0-9A-Za-z_.\- ]", "", row["model"]).strip().replace(" ", "_")
                tracker.log_metrics({f"cv_primary_{label}": row["cv_primary"]})
            tracker.end()
        except Exception as exc:  # pragma: no cover
            logger.warning("MLflow tracking failed: %s", exc)

    # ---- dataset questions
    def describe(self, state: AgentState) -> dict:
        answer = self.llm(describe_prompt(state["standalone_question"], self.ws.schema_text(), state["context"])).strip()
        return {"answer": answer, "status": "ok", "trace": self._t(state, "describe")}

    # ------------------------------------------------------------------ graph
    def _build_graph(self):
        g = StateGraph(AgentState)
        for name, fn in (
            ("route", self.route),
            ("retrieve", self.retrieve),
            ("write_sql", self.write_sql),
            ("run_sql", self.run_sql),
            ("repair_sql", self.repair_sql),
            ("summarize", self.summarize),
            ("fail", self.fail),
            ("plan_ml", self.plan_ml),
            ("run_ml", self.run_ml),
            ("explain_ml", self.explain_ml),
            ("describe", self.describe),
            ("decline", self.decline),
        ):
            g.add_node(name, fn)
        g.add_edge(START, "route")
        g.add_conditional_edges("route", self.after_route, {"retrieve": "retrieve", "decline": "decline"})
        g.add_conditional_edges(
            "retrieve",
            self.after_retrieve,
            {"write_sql": "write_sql", "plan_ml": "plan_ml", "describe": "describe"},
        )
        g.add_edge("write_sql", "run_sql")
        g.add_conditional_edges(
            "run_sql",
            self.after_run_sql,
            {"repair_sql": "repair_sql", "summarize": "summarize", "fail": "fail"},
        )
        g.add_edge("repair_sql", "run_sql")
        g.add_conditional_edges("plan_ml", self.after_plan_ml, {"run_ml": "run_ml", "end": END})
        g.add_conditional_edges("run_ml", self.after_run_ml, {"explain_ml": "explain_ml", "end": END})
        for leaf in ("summarize", "fail", "explain_ml", "describe", "decline"):
            g.add_edge(leaf, END)
        return g.compile()

    # ------------------------------------------------------------------ public API
    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        question = (question or "").strip()
        if not question:
            raise ValueError("Question must not be empty.")
        if not self.ws.table_names():
            raise ValueError("This workspace has no tables yet.")
        started = time.perf_counter()
        final = self.graph.invoke(
            {
                "question": question,
                "history": history or [],
                "sql_attempts": 0,
                "empty_retried": False,
                "trace": [],
            },
            config={"recursion_limit": 40},
        )
        return self._to_result(final, time.perf_counter() - started)

    @staticmethod
    def _to_result(state: dict, elapsed: float) -> dict:
        intent = state.get("intent", "analytics")
        attempts = state.get("sql_attempts", 0)
        confidence = None
        if intent == "analytics":
            if state.get("status") == "failed":
                confidence = "low"
            elif attempts <= 1 and state.get("row_count", 0) > 0:
                confidence = "high"
            else:
                confidence = "medium"
        return {
            "answer": state.get("answer", ""),
            "intent": intent,
            "status": state.get("status", "ok"),
            "confidence": confidence,
            "needs_review": bool(state.get("needs_review")) or confidence == "low",
            "sql": state.get("ok_sql") or state.get("sql") if intent == "analytics" else None,
            "columns": state.get("columns", []),
            "rows": state.get("rows", []),
            "row_count": state.get("row_count", 0),
            "truncated": bool(state.get("truncated")),
            "chart": state.get("chart"),
            "ml_report": state.get("ml_report"),
            "sql_attempts": attempts,
            "standalone_question": state.get("standalone_question"),
            "trace": state.get("trace", []),
            "latency_s": round(elapsed, 2),
        }
