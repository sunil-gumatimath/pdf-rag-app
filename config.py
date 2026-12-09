from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_UPLOADS_DIR_NAME = "uploads"
DEFAULT_MAX_PDF_FILE_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_PDF_PAGES = 1000
DEFAULT_MAX_CHUNKS_PER_PDF = 5000
DEFAULT_MAX_QUESTION_CHARS = 1000
DEFAULT_MAX_CONTEXT_CHARS = 12000
DEFAULT_MAX_TOP_K = 20
DEFAULT_RATE_LIMIT_PER_MINUTE = 30
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60
DEFAULT_RATE_LIMIT_DB_PATH = ".rate_limit.sqlite3"
DEFAULT_INNGEST_API_BASE = "http://127.0.0.1:8288/v1"
DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"
DEFAULT_QDRANT_COLLECTION = "docs"
DEFAULT_INNGEST_APP_ID = "rag_app"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_EMBED_DIM = 3072
DEFAULT_LLM_MODEL = "gemini-3.6-flash"


def _get_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Environment variable {name} must be a boolean.")


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer.") from exc


def _get_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return float(value.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number.") from exc


def _get_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    cleaned = value.strip()
    return cleaned or default


def _get_optional_str(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _require_env(name: str) -> str:
    value = _get_optional_str(name)
    if value is None:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


@dataclass(frozen=True)
class Settings:
    google_api_key: str
    inngest_app_id: str
    inngest_is_production: bool
    inngest_signing_key: str | None
    inngest_event_key: str | None
    documents_token: str | None
    inngest_api_base: str
    qdrant_url: str
    qdrant_api_key: str | None
    qdrant_collection: str
    embedding_model: str
    embedding_dim: int
    llm_model: str
    uploads_dir: Path
    rate_limit_db_path: Path
    max_pdf_file_bytes: int
    max_pdf_pages: int
    max_chunks_per_pdf: int
    max_question_chars: int
    max_context_chars: int
    max_top_k: int
    search_score_threshold: float
    rate_limit_per_minute: int
    rate_limit_window_seconds: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    uploads_dir_name = _get_str("UPLOADS_DIR", DEFAULT_UPLOADS_DIR_NAME)

    settings = Settings(
        google_api_key=_require_env("GOOGLE_API_KEY"),
        inngest_app_id=_get_str("INNGEST_APP_ID", DEFAULT_INNGEST_APP_ID),
        inngest_is_production=_get_bool("INNGEST_IS_PRODUCTION", False),
        inngest_signing_key=_get_optional_str("INNGEST_SIGNING_KEY"),
        inngest_event_key=_get_optional_str("INNGEST_EVENT_KEY"),
        documents_token=_get_optional_str("DOCUMENTS_TOKEN"),
        inngest_api_base=_get_str("INNGEST_API_BASE", DEFAULT_INNGEST_API_BASE),
        qdrant_url=_get_str("QDRANT_URL", DEFAULT_QDRANT_URL),
        qdrant_api_key=_get_optional_str("QDRANT_API_KEY"),
        qdrant_collection=_get_str("QDRANT_COLLECTION", DEFAULT_QDRANT_COLLECTION),
        embedding_model=_get_str("EMBED_MODEL", DEFAULT_EMBED_MODEL),
        embedding_dim=_get_int("EMBED_DIM", DEFAULT_EMBED_DIM),
        llm_model=_get_str("LLM_MODEL", DEFAULT_LLM_MODEL),
        uploads_dir=_resolve_project_path(uploads_dir_name, "UPLOADS_DIR"),
        rate_limit_db_path=_resolve_project_path(
            _get_str("RATE_LIMIT_DB_PATH", DEFAULT_RATE_LIMIT_DB_PATH),
            "RATE_LIMIT_DB_PATH",
        ),
        max_pdf_file_bytes=_get_max_pdf_file_bytes(),
        max_pdf_pages=_get_int("MAX_PDF_PAGES", DEFAULT_MAX_PDF_PAGES),
        max_chunks_per_pdf=_get_int(
            "MAX_CHUNKS_PER_PDF", DEFAULT_MAX_CHUNKS_PER_PDF
        ),
        max_question_chars=_get_int("MAX_QUESTION_CHARS", DEFAULT_MAX_QUESTION_CHARS),
        max_context_chars=_get_int("MAX_CONTEXT_CHARS", DEFAULT_MAX_CONTEXT_CHARS),
        max_top_k=_get_int("MAX_TOP_K", DEFAULT_MAX_TOP_K),
        search_score_threshold=_get_float("SEARCH_SCORE_THRESHOLD", 0.0), 
        rate_limit_per_minute=_get_int(
            "RATE_LIMIT_PER_MINUTE", DEFAULT_RATE_LIMIT_PER_MINUTE
        ),
        rate_limit_window_seconds=_get_int(
            "RATE_LIMIT_WINDOW_SECONDS", DEFAULT_RATE_LIMIT_WINDOW_SECONDS
        ),
    )

    validate_settings(settings)
    return settings


def _get_max_pdf_file_bytes() -> int:
    if _get_optional_str("MAX_PDF_FILE_BYTES") is not None:
        return _get_int("MAX_PDF_FILE_BYTES", DEFAULT_MAX_PDF_FILE_BYTES)

    max_pdf_mb = _get_optional_str("MAX_PDF_FILE_MB")
    if max_pdf_mb is not None:
        size_mb = _get_int(
            "MAX_PDF_FILE_MB", DEFAULT_MAX_PDF_FILE_BYTES // (1024 * 1024)
        )
        return size_mb * 1024 * 1024

    return DEFAULT_MAX_PDF_FILE_BYTES


def validate_settings(settings: Settings) -> None:
    if settings.inngest_is_production and not settings.inngest_signing_key:
        raise ValueError(
            "INNGEST_SIGNING_KEY is required when INNGEST_IS_PRODUCTION=true."
        )

    if settings.inngest_is_production and not settings.inngest_event_key:
        raise ValueError(
            "INNGEST_EVENT_KEY is required when INNGEST_IS_PRODUCTION=true"
            " (the Streamlit UI sends events with it)."
        )

    if settings.inngest_is_production and not settings.documents_token:
        raise ValueError(
            "DOCUMENTS_TOKEN is required when INNGEST_IS_PRODUCTION=true"
            " (it protects /documents behind any proxy, where every"
            " caller otherwise looks like localhost)."
        )

    if not 128 <= settings.embedding_dim <= 3072:
        raise ValueError(
            "EMBED_DIM must be between 128 and 3072 (the supported"
            " output sizes for the embedding model)."
        )

    if settings.max_pdf_file_bytes <= 0:
        raise ValueError("MAX_PDF_FILE_BYTES must be greater than 0.")

    if settings.max_pdf_pages <= 0:
        raise ValueError("MAX_PDF_PAGES must be greater than 0.")

    if settings.max_chunks_per_pdf <= 0:
        raise ValueError("MAX_CHUNKS_PER_PDF must be greater than 0.")

    if settings.max_question_chars <= 0:
        raise ValueError("MAX_QUESTION_CHARS must be greater than 0.")

    if settings.max_context_chars <= 0:
        raise ValueError("MAX_CONTEXT_CHARS must be greater than 0.")

    if settings.max_top_k <= 0:
        raise ValueError("MAX_TOP_K must be greater than 0.")

    if not 0.0 <= settings.search_score_threshold < 1.0:
        raise ValueError("SEARCH_SCORE_THRESHOLD must be at least 0 and less than 1.") 

    if settings.rate_limit_per_minute <= 0:
        raise ValueError("RATE_LIMIT_PER_MINUTE must be greater than 0.")

    if settings.rate_limit_window_seconds <= 0:
        raise ValueError("RATE_LIMIT_WINDOW_SECONDS must be greater than 0.")

    _validate_http_url(settings.inngest_api_base, "INNGEST_API_BASE")
    if not settings.inngest_is_production:
        _validate_localhost_url(settings.inngest_api_base, "INNGEST_API_BASE")
    _validate_http_url(settings.qdrant_url, "QDRANT_URL")


@dataclass(frozen=True)
class UISettings:
    """Settings the Streamlit UI actually needs.

    Deliberately excludes GOOGLE_API_KEY and the Qdrant credentials:
    the UI only sends Inngest events, polls run output, saves uploads
    to the shared folder, and calls /documents with DOCUMENTS_TOKEN.
    """

    inngest_is_production: bool
    inngest_signing_key: str | None
    inngest_event_key: str | None
    documents_token: str | None
    inngest_api_base: str
    uploads_dir: Path
    max_pdf_file_bytes: int
    max_question_chars: int
    max_top_k: int


def load_ui_settings() -> UISettings:
    settings = UISettings(
        inngest_is_production=_get_bool("INNGEST_IS_PRODUCTION", False),
        inngest_signing_key=_get_optional_str("INNGEST_SIGNING_KEY"),
        inngest_event_key=_get_optional_str("INNGEST_EVENT_KEY"),
        documents_token=_get_optional_str("DOCUMENTS_TOKEN"),
        inngest_api_base=_get_str("INNGEST_API_BASE", DEFAULT_INNGEST_API_BASE),
        uploads_dir=_resolve_project_path(
            _get_str("UPLOADS_DIR", DEFAULT_UPLOADS_DIR_NAME), "UPLOADS_DIR"
        ),
        max_pdf_file_bytes=_get_max_pdf_file_bytes(),
        max_question_chars=_get_int("MAX_QUESTION_CHARS", DEFAULT_MAX_QUESTION_CHARS),
        max_top_k=_get_int("MAX_TOP_K", DEFAULT_MAX_TOP_K),
    )
    if settings.inngest_is_production and not settings.inngest_signing_key:
        raise ValueError(
            "INNGEST_SIGNING_KEY is required when INNGEST_IS_PRODUCTION=true"
            " (run-output polling authenticates with it)."
        )
    if settings.inngest_is_production and not settings.inngest_event_key:
        raise ValueError(
            "INNGEST_EVENT_KEY is required when INNGEST_IS_PRODUCTION=true"
            " (the UI sends events with it)."
        )
    if settings.max_pdf_file_bytes <= 0:
        raise ValueError("MAX_PDF_FILE_BYTES must be greater than 0.")
    if settings.max_question_chars <= 0:
        raise ValueError("MAX_QUESTION_CHARS must be greater than 0.")
    if settings.max_top_k <= 0:
        raise ValueError("MAX_TOP_K must be greater than 0.")
    _validate_http_url(settings.inngest_api_base, "INNGEST_API_BASE")
    if not settings.inngest_is_production:
        _validate_localhost_url(settings.inngest_api_base, "INNGEST_API_BASE")
    return settings


def ensure_ui_runtime_ready() -> UISettings:
    try:
        settings = load_ui_settings()
    except ValueError as exc:
        sys.exit(str(exc))
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    return settings


def _validate_http_url(value: str, env_name: str) -> None:
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{env_name} must be a valid http(s) URL.")


def _validate_localhost_url(value: str, env_name: str) -> None:
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower()
    # "inngest" is the service name used by docker-compose.
    if host not in {"127.0.0.1", "localhost", "inngest"}:
        raise ValueError(f"{env_name} must target localhost, 127.0.0.1 or inngest.")


def _resolve_project_path(value: str, env_name: str) -> Path:
    raw = Path(value.strip())
    candidate = raw if raw.is_absolute() else (PROJECT_ROOT / raw)
    resolved = candidate.resolve()
    project_root_resolved = PROJECT_ROOT.resolve()

    try:
        resolved.relative_to(project_root_resolved)
    except ValueError as exc:
        raise ValueError(f"{env_name} must stay within the project directory.") from exc

    return resolved


def sanitize_upload_filename(filename: str) -> str:
    name = Path(filename).name.strip()
    if not name:
        raise ValueError("Uploaded file must have a file name.")
    if name in {".", ".."}:
        raise ValueError("Invalid uploaded file name.")
    if not name.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are allowed.")
    return name


def safe_upload_path(filename: str, uploads_dir: Path | None = None) -> Path:
    # The UI passes its own uploads_dir so it never needs GOOGLE_API_KEY
    # just to resolve a path; the API defaults to the shared settings.
    base = (uploads_dir or get_settings().uploads_dir).resolve()
    safe_name = sanitize_upload_filename(filename)
    path = (base / safe_name).resolve()

    try:
        path.relative_to(base)
    except ValueError as exc:
        raise ValueError("Unsafe upload path detected.") from exc

    return path


def ensure_runtime_ready() -> Settings:
    try:
        settings = get_settings()
    except ValueError as exc:
        sys.exit(str(exc))

    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.rate_limit_db_path.parent.mkdir(parents=True, exist_ok=True)
    return settings
