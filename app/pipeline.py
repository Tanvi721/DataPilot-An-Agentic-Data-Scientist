"""Workspace manager: creates workspaces, builds their knowledge bases and agents."""
from __future__ import annotations

import json
import logging
import shutil
import threading
import uuid
from pathlib import Path

from app.agent import DataAgent
from app.config import Settings, get_settings
from app.datastore import Workspace
from app.embeddings import SentenceTransformerEmbedder
from app.knowledge import GLOSSARY_SUFFIXES, KnowledgeBase
from app.llm import LLMCall, make_llm_call
from app.sql_guard import validate_sql
from app.vectorstore import Embedder, HybridStore

logger = logging.getLogger(__name__)


class WorkspaceManager:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        llm: LLMCall | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or SentenceTransformerEmbedder(self.settings.embedding_model)
        self.llm = llm or make_llm_call()
        self._cache: dict[str, tuple[Workspace, KnowledgeBase, DataAgent]] = {}
        self._lock = threading.RLock()
        self.settings.workspaces_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ creation
    def create(self, paths: list[Path], name: str | None = None) -> dict:
        if not paths:
            raise ValueError("Upload at least one CSV, Excel or SQLite file.")
        workspace_id = uuid.uuid4().hex[:10]
        ws = Workspace.create(self.settings.workspaces_dir, workspace_id, name)
        try:
            uploads = ws.root / "uploads"
            uploads.mkdir(exist_ok=True)
            copies = []
            for p in paths:
                dest = uploads / Path(p).name
                shutil.copy2(p, dest)
                copies.append(dest)
            ws.load_files(copies)
            kb = KnowledgeBase(HybridStore(self.embedder, ws.root / "kb"))
            kb.rebuild_schema(ws.schema())
        except Exception:
            shutil.rmtree(ws.root, ignore_errors=True)
            raise
        with self._lock:
            self._cache[workspace_id] = (ws, kb, DataAgent(ws, kb, self.llm, self.settings))
        return self.summary(workspace_id)

    def create_sample(self) -> dict:
        import tempfile

        from scripts.make_sample_data import generate

        tmp = Path(tempfile.mkdtemp(prefix="datapilot_sample_"))
        try:
            return self.create(generate(tmp), name="Sample: SaaS customers, orders & tickets")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------------------------ access
    def get(self, workspace_id: str) -> tuple[Workspace, KnowledgeBase, DataAgent]:
        with self._lock:
            cached = self._cache.get(workspace_id)
            if cached:
                return cached
            ws = Workspace.open(self.settings.workspaces_dir, workspace_id)  # KeyError if unknown
            kb = KnowledgeBase(HybridStore.load(ws.root / "kb", self.embedder))
            entry = (ws, kb, DataAgent(ws, kb, self.llm, self.settings))
            self._cache[workspace_id] = entry
            return entry

    def summary(self, workspace_id: str) -> dict:
        ws, kb, _ = self.get(workspace_id)
        return {
            "workspace_id": ws.id,
            "name": ws.name,
            "tables": [
                {
                    "name": t.name,
                    "n_rows": t.n_rows,
                    "columns": [
                        {
                            "name": c.name,
                            "dtype": c.dtype,
                            "n_distinct": c.n_distinct,
                            "null_pct": c.null_pct,
                        }
                        for c in t.columns
                    ],
                }
                for t in ws.schema()
            ],
            "knowledge": {
                "schema_cards": kb.store.count_kind("schema"),
                "glossary_chunks": kb.store.count_kind("glossary"),
                "verified_examples": kb.store.count_kind("example"),
            },
        }

    # ------------------------------------------------------------------ knowledge
    def add_glossary(self, workspace_id: str, paths: list[Path]) -> int:
        ws, kb, _ = self.get(workspace_id)
        docs = ws.root / "docs"
        docs.mkdir(exist_ok=True)
        added = 0
        for p in paths:
            p = Path(p)
            if p.suffix.lower() not in GLOSSARY_SUFFIXES:
                raise ValueError(f"Unsupported document type {p.suffix!r}; use .txt, .md or .pdf.")
            dest = docs / p.name
            shutil.copy2(p, dest)
            added += kb.add_glossary_file(dest)
        return added

    def record_feedback(self, workspace_id: str, question: str, sql: str, helpful: bool) -> dict:
        ws, kb, _ = self.get(workspace_id)
        learned = False
        if helpful:
            cleaned = validate_sql(sql)  # only verified, read-only SQL may become a few-shot example
            learned = kb.add_example(question, cleaned)
        with (ws.root / "feedback.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"question": question, "sql": sql, "helpful": helpful}) + "\n")
        return {"saved": True, "learned_example": learned}


_manager: WorkspaceManager | None = None
_manager_lock = threading.Lock()


def get_manager() -> WorkspaceManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = WorkspaceManager()
        return _manager
