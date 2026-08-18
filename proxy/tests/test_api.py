from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest

from proxy.app import main
from proxy.app.database import Database


class FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self.status_code = status_code
        self.headers = {"content-type": "application/json"}
        self.content = json.dumps(payload).encode()

    async def aread(self) -> bytes:
        return self.content

    async def aclose(self) -> None:
        return None


class FakeStreamResponse(FakeResponse):
    def __init__(self, chunks: list[bytes]) -> None:
        self.status_code = 200
        self.headers = {"content-type": "text/event-stream"}
        self.content = b"".join(chunks)
        self.chunks = chunks

    async def aiter_bytes(self):
        for chunk in self.chunks:
            yield chunk


class FakeClient:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.request: httpx.Request | None = None
        self.closed = False

    def build_request(self, method: str, url: str, **kwargs):
        self.request = httpx.Request(method, url, **kwargs)
        return self.request

    async def send(self, request: httpx.Request, **kwargs) -> FakeResponse:
        return self.response

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_chat_completion_forwards_and_records_request(monkeypatch, tmp_path):
    database = Database(str(tmp_path / "calls.sqlite3"))
    monkeypatch.setattr(main, "database", database)
    fake = FakeClient(
        FakeResponse(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Hello",
                            "reasoning_content": "checked context",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 7,
                    "total_tokens": 18,
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
            }
        )
    )
    monkeypatch.setattr(main, "_new_upstream_client", lambda: fake)

    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer incoming-key"},
            json={
                "baseUrl": "http://provider.example/v1/",
                "api_key": "must-not-be-stored",
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

    assert response.status_code == 200
    assert response.json()["id"] == "chatcmpl-test"
    assert fake.request is not None
    assert str(fake.request.url) == "http://provider.example/v1/chat/completions"
    forwarded = json.loads(fake.request.content)
    assert "baseUrl" not in forwarded
    assert "api_key" not in forwarded
    assert fake.request.headers["authorization"] == "Bearer must-not-be-stored"

    rows = database.list_calls()
    assert len(rows) == 1
    row = rows[0]
    assert row["input_tokens"] == 11
    assert row["output_tokens"] == 7
    assert row["total_tokens"] == 18
    assert row["reasoning_tokens"] == 3
    assert row["reasoning"] == "checked context"
    assert "must-not-be-stored" not in row["input_json"]


@pytest.mark.anyio
async def test_embeddings_forwards_and_records_request(monkeypatch, tmp_path):
    database = Database(str(tmp_path / "calls.sqlite3"))
    monkeypatch.setattr(main, "database", database)
    fake = FakeClient(
        FakeResponse(
            {
                "object": "list",
                "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
                "model": "text-embedding-test",
                "usage": {"prompt_tokens": 4, "total_tokens": 4},
            }
        )
    )
    monkeypatch.setattr(main, "_new_upstream_client", lambda: fake)

    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        response = await client.post(
            "/v1/embeddings",
            json={
                "baseUrl": "http://provider.example/v1/",
                "apiKey": "must-not-be-stored",
                "model": "text-embedding-test",
                "input": ["Hello", "世界"],
                "encoding_format": "float",
            },
        )

    assert response.status_code == 200
    assert response.json()["data"][0]["embedding"] == [0.1, 0.2]
    assert fake.request is not None
    assert str(fake.request.url) == "http://provider.example/v1/embeddings"
    forwarded = json.loads(fake.request.content)
    assert forwarded == {
        "model": "text-embedding-test",
        "input": ["Hello", "世界"],
        "encoding_format": "float",
    }
    assert fake.request.headers["authorization"] == "Bearer must-not-be-stored"

    rows = database.list_calls()
    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "text-embedding-test"
    assert row["input_tokens"] == 4
    assert row["output_tokens"] is None
    assert row["total_tokens"] == 4
    assert "must-not-be-stored" not in row["input_json"]


@pytest.mark.anyio
async def test_requires_base_url(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "database", Database(str(tmp_path / "calls.sqlite3")))
    monkeypatch.setattr(main, "settings", replace(main.settings, default_base_url=None))
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "test-model", "messages": []},
        )

    assert response.status_code == 400
    assert "baseUrl is required" in response.json()["detail"]


@pytest.mark.anyio
async def test_stream_is_forwarded_and_recorded_after_completion(monkeypatch, tmp_path):
    database = Database(str(tmp_path / "calls.sqlite3"))
    monkeypatch.setattr(main, "database", database)
    fake = FakeClient(
        FakeStreamResponse(
            [
                b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n\n',
                b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n',
                b'data: {"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}\n\n',
                b"data: [DONE]\n\n",
            ]
        )
    )
    monkeypatch.setattr(main, "_new_upstream_client", lambda: fake)

    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "baseUrl": "http://provider.example/v1",
                "model": "test-model",
                "stream": True,
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

    assert response.status_code == 200
    assert "[DONE]" in response.text
    rows = database.list_calls()
    assert len(rows) == 1
    assert rows[0]["stream"] == 1
    assert rows[0]["reasoning"] == "think"
    assert rows[0]["input_tokens"] == 2
    assert json.loads(rows[0]["output_json"])["chunks"][-1]["usage"]["total_tokens"] == 3
