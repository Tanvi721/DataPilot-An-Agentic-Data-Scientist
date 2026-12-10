from __future__ import annotations

import json
import re
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from app.config import get_settings
from app.pipeline import WorkspaceManager


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder (no model download needed)."""

    name = "fake-hash-embedder"
    dim = 128

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, zlib.crc32(token.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class FakeLLM:
    """Scripted stand-in for the real LLM; dispatches on the [TASK:...] marker in each prompt."""

    def __init__(self) -> None:
        self.intent = "analytics"
        self.sql_queue: list[str] = []
        self.default_sql = "SELECT COUNT(*) AS n FROM customers"
        self.ml_plan: dict = {"table": "customers", "target": "churned", "task": "classification", "exclude": ["customer_id"]}
        self.fail_tasks: set[str] = set()
        self.tasks: list[str] = []
        self.prompts: dict[str, str] = {}

    def __call__(self, prompt: str) -> str:
        task = re.match(r"\[TASK:(\w+)\]", prompt).group(1)
        self.tasks.append(task)
        self.prompts[task] = prompt
        if task in self.fail_tasks:
            raise RuntimeError(f"simulated {task} failure")
        if task == "ROUTE":
            question = prompt.strip().splitlines()[-1]
            return json.dumps({"intent": self.intent, "standalone_question": question})
        if task in {"SQL", "REPAIR_SQL"}:
            return self.sql_queue.pop(0) if self.sql_queue else self.default_sql
        if task == "SUMMARIZE":
            return "Fake summary of the result."
        if task == "ML_PLAN":
            return json.dumps(self.ml_plan)
        if task == "ML_EXPLAIN":
            return "Fake model explanation."
        if task == "DESCRIBE":
            return "Fake dataset description."
        raise AssertionError(f"unexpected task {task}")


@pytest.fixture
def settings(tmp_path: Path):
    return replace(
        get_settings(),
        llm_api_key="test-key",
        workspaces_dir=tmp_path / "workspaces",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        enable_mlflow=False,
        use_torch=False,
        mask_pii=True,
    )


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def manager(settings, fake_llm) -> WorkspaceManager:
    return WorkspaceManager(settings=settings, embedder=FakeEmbedder(), llm=fake_llm)


@pytest.fixture
def sample_workspace_id(manager) -> str:
    return manager.create_sample()["workspace_id"]
