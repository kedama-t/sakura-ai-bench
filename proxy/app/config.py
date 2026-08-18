from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    database_path: str
    default_base_url: str | None
    upstream_api_key: str | None
    timeout_seconds: float
    log_limit: int


def load_settings() -> Settings:
    """Load configuration from environment variables."""
    return Settings(
        database_path=os.getenv("DATABASE_PATH", "./data/llm_calls.sqlite3"),
        default_base_url=os.getenv("UPSTREAM_BASE_URL") or None,
        upstream_api_key=os.getenv("UPSTREAM_API_KEY") or None,
        timeout_seconds=float(os.getenv("UPSTREAM_TIMEOUT_SECONDS", "120")),
        log_limit=int(os.getenv("LOG_LIMIT", "200")),
    )
