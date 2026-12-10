"""Central configuration. Everything is driven by environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _path(name: str, default: str) -> Path:
    raw = os.getenv(name) or default
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p


def resolve_model_name(name: str) -> str:
    """Return an absolute path if `name` is a local folder, else the name unchanged."""
    local = ROOT / name
    if not Path(name).is_absolute() and local.exists():
        return str(local)
    return name


@dataclass(frozen=True)
class Settings:
    # LLM (any OpenAI-compatible endpoint)
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    # Retrieval
    embedding_model: str
    retrieve_k: int
    schema_full_max_chars: int
    # SQL agent
    sql_max_attempts: int
    sql_row_limit: int
    sql_timeout_s: int
    # AutoML
    automl_cv_folds: int
    automl_max_rows: int
    use_torch: bool
    enable_mlflow: bool
    random_seed: int
    # Safety
    mask_pii: bool
    max_upload_mb: int
    # Paths
    workspaces_dir: Path
    models_dir: Path
    reports_dir: Path
    api_url: str


def get_settings() -> Settings:
    key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()
    if key.lower() in {"your-api-key-here", "changeme"}:
        key = ""
    return Settings(
        llm_api_key=key,
        llm_base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1").strip(),
        llm_model=os.getenv("LLM_MODEL", "openai/gpt-4o-mini").strip(),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip(),
        retrieve_k=_int("RETRIEVE_K", 8),
        schema_full_max_chars=_int("SCHEMA_FULL_MAX_CHARS", 12000),
        sql_max_attempts=_int("SQL_MAX_ATTEMPTS", 4),
        sql_row_limit=_int("SQL_ROW_LIMIT", 500),
        sql_timeout_s=_int("SQL_TIMEOUT_S", 15),
        automl_cv_folds=_int("AUTOML_CV_FOLDS", 3),
        automl_max_rows=_int("AUTOML_MAX_ROWS", 50000),
        use_torch=_bool("USE_TORCH", True),
        enable_mlflow=_bool("ENABLE_MLFLOW", True),
        random_seed=_int("RANDOM_SEED", 42),
        mask_pii=_bool("MASK_PII", True),
        max_upload_mb=_int("MAX_UPLOAD_MB", 50),
        workspaces_dir=_path("WORKSPACES_DIR", "data/workspaces"),
        models_dir=_path("MODELS_DIR", "models"),
        reports_dir=_path("REPORTS_DIR", "reports"),
        api_url=os.getenv("API_URL", "http://localhost:8000").strip(),
    )
