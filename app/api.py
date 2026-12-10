"""FastAPI service.  Run:  uvicorn app.api:app --reload"""
from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.datastore import SUPPORTED_DATA_SUFFIXES
from app.knowledge import GLOSSARY_SUFFIXES
from app.llm import LLMConfigError
from app.pipeline import get_manager
from app.sql_guard import SQLGuardError
from app.utils import sanitize_json
from app.vectorstore import IndexMismatchError

logger = logging.getLogger(__name__)

app = FastAPI(
    title="DataPilot API",
    version="1.0.0",
    description="Agentic data scientist: natural-language SQL, charts, and AutoML over your own tables.",
)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    sql: str = Field(min_length=1, max_length=8000)
    helpful: bool = True


def _save_uploads(files: list[UploadFile], allowed: set[str], directory: Path, max_mb: int) -> list[Path]:
    saved: list[Path] = []
    limit = max_mb * 1024 * 1024
    for f in files:
        name = Path(f.filename or "").name
        suffix = Path(name).suffix.lower()
        if not name or suffix not in allowed:
            raise HTTPException(400, f"Unsupported file {name!r}. Allowed: {', '.join(sorted(allowed))}")
        dest = directory / name
        size = 0
        with dest.open("wb") as out:
            while chunk := f.file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"{name} exceeds the {max_mb} MB upload limit.")
                out.write(chunk)
        saved.append(dest)
    return saved


def _workspace(workspace_id: str):
    try:
        return get_manager().get(workspace_id)
    except KeyError:
        raise HTTPException(404, f"Workspace {workspace_id!r} not found.")
    except IndexMismatchError as exc:
        raise HTTPException(409, str(exc))


@app.get("/health")
def health() -> dict:
    settings = get_manager().settings
    return {"status": "ok", "llm_configured": bool(settings.llm_api_key), "llm_model": settings.llm_model}


@app.post("/workspaces/sample")
def create_sample_workspace() -> dict:
    return sanitize_json(get_manager().create_sample())


@app.post("/workspaces")
def create_workspace(files: list[UploadFile] = File(...), name: str | None = Form(None)) -> dict:
    manager = get_manager()
    tmp = Path(tempfile.mkdtemp(prefix="datapilot_upload_"))
    try:
        paths = _save_uploads(files, SUPPORTED_DATA_SUFFIXES, tmp, manager.settings.max_upload_mb)
        return sanitize_json(manager.create(paths, name=name))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.get("/workspaces/{workspace_id}")
def get_workspace(workspace_id: str) -> dict:
    _workspace(workspace_id)
    return sanitize_json(get_manager().summary(workspace_id))


@app.get("/workspaces/{workspace_id}/preview/{table}")
def preview_table(workspace_id: str, table: str, rows: int = 10) -> dict:
    ws, _, _ = _workspace(workspace_id)
    try:
        result = ws.preview(table, n=max(1, min(rows, 50)))
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    return sanitize_json({"columns": result.columns, "rows": result.rows})


@app.post("/workspaces/{workspace_id}/docs")
def upload_docs(workspace_id: str, files: list[UploadFile] = File(...)) -> dict:
    _workspace(workspace_id)
    manager = get_manager()
    tmp = Path(tempfile.mkdtemp(prefix="datapilot_docs_"))
    try:
        paths = _save_uploads(files, GLOSSARY_SUFFIXES, tmp, manager.settings.max_upload_mb)
        added = manager.add_glossary(workspace_id, paths)
        return {"chunks_added": added, **sanitize_json(manager.summary(workspace_id))["knowledge"]}
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/workspaces/{workspace_id}/ask")
def ask(workspace_id: str, req: AskRequest) -> dict:
    _, _, agent = _workspace(workspace_id)
    try:
        result = agent.ask(req.question, [t.model_dump() for t in req.history])
    except LLMConfigError as exc:
        raise HTTPException(503, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        logger.exception("Agent run failed")
        raise HTTPException(502, f"The agent failed: {type(exc).__name__}: {str(exc)[:300]}")
    return sanitize_json(result)


@app.post("/workspaces/{workspace_id}/feedback")
def feedback(workspace_id: str, req: FeedbackRequest) -> dict:
    _workspace(workspace_id)
    try:
        return get_manager().record_feedback(workspace_id, req.question, req.sql, req.helpful)
    except SQLGuardError as exc:
        raise HTTPException(400, f"That SQL cannot be saved as an example: {exc}")
