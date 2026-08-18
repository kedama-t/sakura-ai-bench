from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def json_text(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, default=str)


class Database:
    def __init__(self, path: str) -> None:
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS llm_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    base_url TEXT NOT NULL,
                    model TEXT,
                    stream INTEGER NOT NULL DEFAULT 0,
                    status_code INTEGER,
                    success INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    total_tokens INTEGER,
                    reasoning_tokens INTEGER,
                    reasoning TEXT,
                    input_json TEXT NOT NULL,
                    output_json TEXT,
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_llm_calls_created_at
                    ON llm_calls(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_llm_calls_base_url
                    ON llm_calls(base_url);
                CREATE INDEX IF NOT EXISTS idx_llm_calls_status_code
                    ON llm_calls(status_code);
                """
            )

    def insert_call(self, call: dict[str, Any]) -> None:
        columns = (
            "request_id",
            "created_at",
            "base_url",
            "model",
            "stream",
            "status_code",
            "success",
            "latency_ms",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "reasoning_tokens",
            "reasoning",
            "input_json",
            "output_json",
            "error",
        )
        values = [
            call.get("request_id"),
            call.get("created_at"),
            call.get("base_url"),
            call.get("model"),
            int(bool(call.get("stream"))),
            call.get("status_code"),
            int(bool(call.get("success"))),
            call.get("latency_ms"),
            call.get("input_tokens"),
            call.get("output_tokens"),
            call.get("total_tokens"),
            call.get("reasoning_tokens"),
            call.get("reasoning"),
            call.get("input_json")
            if isinstance(call.get("input_json"), str)
            else json_text(call.get("input_json")),
            call.get("output_json")
            if isinstance(call.get("output_json"), str)
            else json_text(call.get("output_json")),
            call.get("error"),
        ]
        placeholders = ", ".join("?" for _ in columns)
        with self.connect() as connection:
            connection.execute(
                f"INSERT INTO llm_calls ({', '.join(columns)}) VALUES ({placeholders})",
                values,
            )

    def list_calls(
        self,
        *,
        limit: int = 200,
        offset: int = 0,
        base_url: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        parameters: list[Any] = []
        if base_url:
            conditions.append("base_url = ?")
            parameters.append(base_url)
        if status == "success":
            conditions.append("success = 1")
        elif status == "error":
            conditions.append("success = 0")

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"""
            SELECT id, request_id, created_at, base_url, model, stream,
                   status_code, success, latency_ms, input_tokens,
                   output_tokens, total_tokens, reasoning_tokens, reasoning,
                   input_json, output_json, error
            FROM llm_calls
            {where}
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
        """
        parameters.extend([max(1, min(limit, 1000)), max(0, offset)])
        with self.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def base_urls(self) -> list[str]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT DISTINCT base_url FROM llm_calls ORDER BY base_url"
            ).fetchall()
        return [row[0] for row in rows]

    def stats(self) -> dict[str, Any]:
        query = """
            SELECT COUNT(*) AS calls,
                   COALESCE(SUM(success = 0), 0) AS errors,
                   COALESCE(AVG(latency_ms), 0) AS average_latency_ms,
                   COALESCE(SUM(input_tokens), 0) AS input_tokens,
                   COALESCE(SUM(output_tokens), 0) AS output_tokens,
                   COALESCE(SUM(total_tokens), 0) AS total_tokens
            FROM llm_calls
        """
        with self.connect() as connection:
            row = connection.execute(query).fetchone()
        return dict(row)
