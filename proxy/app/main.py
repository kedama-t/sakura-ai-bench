from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .config import Settings, load_settings
from .database import Database, json_text

settings: Settings = load_settings()
database = Database(settings.database_path)

app = FastAPI(
    title="OpenAI Compatible LLM Observability Proxy",
    description="Routes chat completion and embedding requests and records their usage and latency.",
    version="1.0.0",
)

WRAPPER_FIELDS = {
    "baseUrl",
    "base_url",
    "api_key",
    "apiKey",
    "upstream_api_key",
    "upstreamApiKey",
}
API_KEY_FIELDS = {"api_key", "apiKey", "upstream_api_key", "upstreamApiKey"}
FORWARDED_HEADERS = (
    "authorization",
    "api-key",
    "x-api-key",
    "openai-organization",
    "openai-project",
)


def _json_body(value: Any) -> Any:
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        if isinstance(value, bytes):
            return {"raw": value.decode("utf-8", errors="replace")}
        return {"raw": str(value)}


def _validate_base_url(value: str) -> str:
    value = value.strip()
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(
            status_code=400,
            detail="baseUrl must be an absolute http:// or https:// URL",
        )
    if parsed.fragment:
        raise HTTPException(
            status_code=400,
            detail="baseUrl must not contain a URL fragment",
        )
    return value.rstrip("/")


def _endpoint_url(base_url: str, endpoint: str) -> str:
    parsed = urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith(f"/{endpoint}"):
        return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))
    return urlunsplit(
        (parsed.scheme, parsed.netloc, f"{path}/{endpoint}", parsed.query, "")
    )


def _completion_url(base_url: str) -> str:
    return _endpoint_url(base_url, "chat/completions")


def _embeddings_url(base_url: str) -> str:
    return _endpoint_url(base_url, "embeddings")


def _select_base_url(payload: Mapping[str, Any]) -> str:
    value = payload.get("baseUrl") or payload.get("base_url") or settings.default_base_url
    if not value:
        raise HTTPException(
            status_code=400,
            detail="baseUrl is required when UPSTREAM_BASE_URL is not configured",
        )
    if not isinstance(value, str):
        raise HTTPException(status_code=400, detail="baseUrl must be a string")
    return _validate_base_url(value)


def _safe_input(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key not in API_KEY_FIELDS}


def _upstream_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key not in WRAPPER_FIELDS}


def _build_headers(request: Request, payload: Mapping[str, Any], stream: bool) -> dict[str, str]:
    headers = {"content-type": "application/json"}
    for name in FORWARDED_HEADERS:
        value = request.headers.get(name)
        if value:
            headers[name] = value

    api_key = next((payload.get(name) for name in API_KEY_FIELDS if payload.get(name)), None)
    api_key = api_key or settings.upstream_api_key
    if api_key:
        headers["authorization"] = (
            api_key if str(api_key).lower().startswith("bearer ") else f"Bearer {api_key}"
        )
    headers["accept"] = "text/event-stream" if stream else "application/json"
    return headers


def _reasoning_values(value: Any) -> list[Any]:
    values: list[Any] = []

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                if key in {"reasoning", "reasoning_content", "reasoning_summary"}:
                    if child is not None and child != "":
                        values.append(child)
                    continue
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(value)
    return values


def _extract_reasoning(value: Any) -> str | None:
    values = _reasoning_values(value)
    if not values:
        return None
    if all(isinstance(item, str) for item in values):
        return "".join(values)
    return json_text(values)


def _find_usage(value: Any) -> dict[str, Any]:
    found: dict[str, Any] = {}

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            usage = node.get("usage")
            if isinstance(usage, dict):
                found.update(usage)
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(value)
    return found


def _usage_values(output: Any) -> tuple[int | None, int | None, int | None, int | None]:
    usage = _find_usage(output)

    def integer(*keys: str) -> int | None:
        for key in keys:
            value = usage.get(key)
            if isinstance(value, (int, float)):
                return int(value)
        return None

    input_tokens = integer("prompt_tokens", "input_tokens")
    output_tokens = integer("completion_tokens", "output_tokens")
    total_tokens = integer("total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    details = usage.get("completion_tokens_details")
    reasoning_tokens = (
        int(details["reasoning_tokens"])
        if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), (int, float))
        else integer("reasoning_tokens")
    )
    return input_tokens, output_tokens, total_tokens, reasoning_tokens


def _record(
    *,
    request_id: str,
    created_at: str,
    base_url: str,
    payload: Mapping[str, Any],
    output: Any,
    status_code: int | None,
    latency_ms: float,
    error: str | None = None,
) -> None:
    input_tokens, output_tokens, total_tokens, reasoning_tokens = _usage_values(output)
    database.insert_call(
        {
            "request_id": request_id,
            "created_at": created_at,
            "base_url": base_url,
            "model": payload.get("model"),
            "stream": bool(payload.get("stream", False)),
            "status_code": status_code,
            "success": error is None and status_code is not None and status_code < 400,
            "latency_ms": round(latency_ms, 3),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "reasoning_tokens": reasoning_tokens,
            "reasoning": _extract_reasoning(output),
            "input_json": _safe_input(payload),
            "output_json": output,
            "error": error,
        }
    )


def _response_headers(response: httpx.Response) -> dict[str, str]:
    allowed = {"content-type", "cache-control", "x-request-id", "openai-processing-ms"}
    return {key: value for key, value in response.headers.items() if key in allowed}


def _error_payload(message: str, error_type: str = "upstream_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type}}


def _new_upstream_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=settings.timeout_seconds)


async def _stream_and_record(
    upstream: httpx.Response,
    client: httpx.AsyncClient,
    *,
    request_id: str,
    created_at: str,
    base_url: str,
    payload: Mapping[str, Any],
    started: float,
) -> AsyncIterator[bytes]:
    chunks: list[bytes] = []
    stream_error: str | None = None
    try:
        async for chunk in upstream.aiter_bytes():
            chunks.append(chunk)
            yield chunk
    except BaseException as exc:
        stream_error = str(exc) or exc.__class__.__name__
        raise
    finally:
        output = {"chunks": []}
        if chunks:
            raw_stream = b"".join(chunks).decode("utf-8", errors="replace")
            events: list[Any] = []
            for line in raw_stream.splitlines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data and data != "[DONE]":
                    events.append(_json_body(data))
            output = {"chunks": events}
        await upstream.aclose()
        await client.aclose()
        _record(
            request_id=request_id,
            created_at=created_at,
            base_url=base_url,
            payload=payload,
            output=output,
            status_code=upstream.status_code,
            latency_ms=(time.perf_counter() - started) * 1000,
            error=stream_error,
        )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    configured = [item.strip() for item in os.getenv("MODELS", "").split(",") if item.strip()]
    if not configured and os.getenv("DEFAULT_MODEL"):
        configured = [os.environ["DEFAULT_MODEL"]]
    return {
        "object": "list",
        "data": [
            {"id": model, "object": "model", "created": 0, "owned_by": "proxy"}
            for model in configured
        ],
    }


async def _proxy_request(
    request: Request,
    url_builder: Callable[[str], str],
) -> Response:
    try:
        payload = await request.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")

    base_url = _select_base_url(payload)
    upstream_url = url_builder(base_url)
    stream = bool(payload.get("stream", False))
    request_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    headers = _build_headers(request, payload, stream)
    upstream_body = _upstream_payload(payload)
    client = _new_upstream_client()

    try:
        upstream_request = client.build_request(
            "POST",
            upstream_url,
            headers=headers,
            json=upstream_body,
        )
        upstream = await client.send(upstream_request, stream=stream)
    except httpx.HTTPError as exc:
        await client.aclose()
        message = f"Could not reach upstream API: {exc}"
        _record(
            request_id=request_id,
            created_at=created_at,
            base_url=base_url,
            payload=payload,
            output=_error_payload(message, "upstream_connection_error"),
            status_code=502,
            latency_ms=(time.perf_counter() - started) * 1000,
            error=message,
        )
        return JSONResponse(
            status_code=502,
            content=_error_payload(message, "upstream_connection_error"),
            headers={"x-request-id": request_id},
        )

    if stream and upstream.status_code < 400:
        response_headers = _response_headers(upstream)
        response_headers["x-request-id"] = request_id
        return StreamingResponse(
            _stream_and_record(
                upstream,
                client,
                request_id=request_id,
                created_at=created_at,
                base_url=base_url,
                payload=payload,
                started=started,
            ),
            status_code=upstream.status_code,
            headers=response_headers,
            media_type="text/event-stream",
        )

    body = await upstream.aread()
    status_code = upstream.status_code
    response_headers = _response_headers(upstream)
    await upstream.aclose()
    await client.aclose()
    output = _json_body(body)
    error = None if status_code < 400 else f"Upstream returned HTTP {status_code}"
    _record(
        request_id=request_id,
        created_at=created_at,
        base_url=base_url,
        payload=payload,
        output=output,
        status_code=status_code,
        latency_ms=(time.perf_counter() - started) * 1000,
        error=error,
    )
    response_headers["x-request-id"] = request_id
    if isinstance(output, (dict, list)):
        return JSONResponse(status_code=status_code, content=output, headers=response_headers)
    return Response(
        content=body,
        status_code=status_code,
        headers=response_headers,
        media_type=upstream.headers.get("content-type"),
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    return await _proxy_request(request, _completion_url)


@app.post("/v1/embeddings")
async def embeddings(request: Request) -> Response:
    return await _proxy_request(request, _embeddings_url)


@app.get("/logs")
async def logs(
    limit: int = 100,
    offset: int = 0,
    base_url: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    return {
        "data": database.list_calls(
            limit=limit,
            offset=offset,
            base_url=base_url,
            status=status,
        )
    }


@app.get("/stats")
async def stats() -> dict[str, Any]:
    return database.stats()
