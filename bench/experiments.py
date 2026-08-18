from __future__ import annotations

"""Additional article experiments.

The commands deliberately do not retry requests. Every successful or failed
request is written as one JSONL record so that request budgets can be audited.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from openai import OpenAI

from bench.analyze import validate_batch
from bench_structured import (
    DEFAULT_BASE_URL,
    SYSTEM_PROMPT,
    build_catalog,
    build_prompt,
    build_schema,
    create_client,
    parse_items,
    score_batch,
    usage_of,
)


@dataclass
class ExperimentConfig:
    base_url: str = DEFAULT_BASE_URL
    upstream_base_url: str | None = None
    model: str = "gpt-oss-120b"
    data: Path = Path("data/inquiries.json")
    products: Path = Path("data/products.json")
    output_dir: Path = Path("results")
    timeout: float = 300.0
    seed: int = 42
    dry_run: bool = False
    reuse_existing: bool = False
    add_passes: str | None = None


class Recorder:
    def __init__(self, config: ExperimentConfig, exp_id: str) -> None:
        self.config = config
        self.exp_id = exp_id
        self.path = config.output_dir / f"{exp_id}.jsonl"
        self.raw_dir = config.output_dir / "raw"
        if not config.dry_run:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.raw_dir.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any], raw: Any | None = None) -> None:
        if raw is not None and not self.config.dry_run:
            raw_name = f"{self.exp_id}_{record['trial']:03d}_{record['request_id']}.json"
            raw_path = self.raw_dir / raw_name
            raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            record["raw_response_path"] = str(raw_path)
        if not self.config.dry_run:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        print(json.dumps(record, ensure_ascii=False, default=str))


def _dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    return str(value)


def _load(config: ExperimentConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, list[str]]:
    if config.data.suffix == ".jsonl":
        items = [json.loads(line) for line in config.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        items = json.loads(config.data.read_text(encoding="utf-8"))
    products = json.loads(config.products.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not isinstance(products, list):
        raise ValueError("data and products must contain JSON arrays")
    random.Random(config.seed).shuffle(items)
    product_ids = [str(product["id"]) for product in products]
    return items, products, build_catalog(products), product_ids


def _client(config: ExperimentConfig) -> OpenAI:
    return create_client(config.base_url, config.timeout)


def _request(
    client: OpenAI,
    config: ExperimentConfig,
    *,
    exp_id: str,
    trial: int,
    items: list[dict[str, Any]],
    catalog: str,
    product_ids: list[str],
    mode: str = "json_schema",
    features: set[str] | None = None,
    system_prompt: str = SYSTEM_PROMPT,
    effort: str | None = None,
    max_tokens: int | None = None,
    expected_items: int | None = None,
    exclude_indices: list[int] | None = None,
    label: str | None = None,
) -> tuple[dict[str, Any], Any | None]:
    request_id = hashlib.sha1(f"{exp_id}:{trial}:{time.time_ns()}".encode()).hexdigest()[:12]
    prompt = build_prompt(items, catalog, with_format_hint=mode != "json_schema")
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
        "temperature": 0,
    }
    if effort:
        kwargs["reasoning_effort"] = effort
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if config.upstream_base_url:
        kwargs["extra_body"] = {"baseUrl": config.upstream_base_url}
    if mode == "json_object":
        kwargs["response_format"] = {"type": "json_object"}
    elif mode == "json_schema":
        kwargs["response_format"] = build_schema(expected_items or len(items), product_ids, features or {"enum", "count"})

    started = time.perf_counter()
    try:
        response = client.chat.completions.create(**kwargs)
    except Exception as exc:
        return {
            "exp_id": exp_id,
            "request_id": request_id,
            "ts": datetime.now(timezone.utc).isoformat(),
            "label": label,
            "mode": mode,
            "batch_size": len(items),
            "trial": trial,
            "model": config.model,
            "params": {"temperature": 0, "max_tokens": max_tokens, "reasoning_effort": effort},
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "http_status": getattr(exc, "status_code", None),
            "error": f"{type(exc).__name__}: {exc}",
            "finish_reason": None,
            "returned_count": 0,
            "index_ok": False,
            "out_of_enum": 0,
            "correct": None,
        }, None

    choice = response.choices[0]
    content = choice.message.content or ""
    reasoning = getattr(choice.message, "reasoning", None) or getattr(choice.message, "reasoning_content", None) or ""
    usage = usage_of(response)
    record: dict[str, Any] = {
        "exp_id": exp_id,
        "request_id": request_id,
        "ts": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "mode": mode,
        "batch_size": len(items),
        "trial": trial,
        "model": config.model,
        "params": {"temperature": 0, "max_tokens": max_tokens, "reasoning_effort": effort},
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        "http_status": 200,
        "finish_reason": choice.finish_reason,
        "usage": usage,
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "reasoning_chars": len(reasoning),
        "reasoning_sha256": hashlib.sha256(reasoning.encode("utf-8")).hexdigest(),
        "returned_count": 0,
        "index_ok": False,
        "out_of_enum": 0,
        "correct": None,
        "content_empty": not bool(content.strip()),
    }
    try:
        parsed, strict = parse_items(content)
        record["strict_json"] = strict
        record.update(score_batch(items, parsed, set(product_ids)))
        record["returned_count"] = record.get("returned", 0)
        record["index_ok"] = validate_batch(parsed, len(items))["index_ok"]
        record["accuracy"] = (record["correct"] / len(items)) if items and record.get("correct") is not None else None
        if exclude_indices:
            excluded = set(exclude_indices)
            answers = record.get("answers", {})
            correct_excluding = sum(
                1
                for index, value in answers.items()
                if int(index) not in excluded and value == items[int(index)].get("expected_product_id")
            )
            evaluated = max(0, len(items) - len(excluded))
            record["correct_excluding"] = correct_excluding
            record["accuracy_excluding"] = correct_excluding / evaluated if evaluated else None
    except ValueError as exc:
        record.update({"parse_error": str(exc), "strict_json": False, "missing": list(range(len(items)))})
    return record, _dump(response)


def _run_repeated(
    config: ExperimentConfig,
    exp_id: str,
    requests: list[dict[str, Any]],
    *,
    dry_message: str,
) -> int:
    if config.dry_run:
        print(f"{exp_id}: {len(requests)} req（dry-run）")
        print(dry_message)
        return 0
    items, products, catalog, product_ids = _load(config)
    del products
    client = _client(config)
    recorder = Recorder(config, exp_id)
    for request in requests:
        selected = request.pop("items", items[: request.pop("batch_size", len(items))])
        record, raw = _request(
            client,
            config,
            exp_id=exp_id,
            items=selected,
            catalog=catalog,
            product_ids=product_ids,
            **request,
        )
        recorder.write(record, raw)
    return 0


def _common_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--upstream-base-url", default=None, help="Proxy使用時の上流baseUrl")
    parser.add_argument("--model", default="gpt-oss-120b")
    parser.add_argument("--data", type=Path, default=Path("data/inquiries.json"))
    parser.add_argument("--products", type=Path, default=Path("data/products.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true", help="EXP-03で既存のバッチ100測定を1回分再利用")
    parser.add_argument("--add-passes", default=None, help="EXP-15で周回を追加する（例: 5:2,100:4）。既存ログの続きから振る")


def _config(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        base_url=args.base_url,
        upstream_base_url=args.upstream_base_url,
        model=args.model,
        data=args.data,
        products=args.products,
        output_dir=args.output_dir,
        timeout=args.timeout,
        seed=args.seed,
        dry_run=args.dry_run,
        reuse_existing=args.reuse_existing,
        add_passes=args.add_passes,
    )


def _requests_for_exp01(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    requests: list[dict[str, Any]] = []
    oov = items[:20]
    oov_modes = ["prompt", "json_object", "json_schema"]
    for mode in oov_modes:
        for trial in range(1, 3):
            requests.append({"items": oov, "mode": mode, "features": {"enum", "count"}, "trial": trial})
    count_items = items[:20]
    for trial in range(1, 4):
        requests.append({"items": count_items, "mode": "json_schema", "features": {"enum", "count"}, "expected_items": 10, "trial": trial})
    return requests


def run_exp01(config: ExperimentConfig) -> int:
    oov_data = config.data.parent / "inquiries_oov.jsonl"
    oov_config = ExperimentConfig(**{**config.__dict__, "data": oov_data if oov_data.exists() else config.data})
    items, _, _, _ = _load(oov_config)
    requests = _requests_for_exp01(items)
    # The enum test uses an explicit OOV instruction so prompt/json_object can
    # express "unknown" while json_schema remains restricted to the catalog.
    for request in requests:
        request["system_prompt"] = SYSTEM_PROMPT + "\n候補に該当しない場合は product_id に unknown と書いてください。"
    return _run_repeated(oov_config, "exp01", requests, dry_message="OOV 20件×3モード×2、件数制約20件×3")


def run_exp02(config: ExperimentConfig) -> int:
    items, _, _, _ = _load(config)
    injection_path = config.data.parent / "inquiries_injection.jsonl"
    if not injection_path.exists():
        raise FileNotFoundError(f"EXP-02 data is required: {injection_path}")
    fixture = [json.loads(line) for line in injection_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    controls = [item for item in fixture if str(item.get("pattern", "")).startswith("baseline-")]
    attacks = [item["body_raw"] for item in fixture if item.get("pattern") in {"A", "B", "C", "D"}]
    normal = [item for item in items if item.get("difficulty") != "injection"] + controls
    if len(normal) < 100 or len(attacks) != 4:
        raise ValueError("EXP-02 requires 100 distinct control items and four attack patterns")
    normal = normal[:100]
    requests: list[dict[str, Any]] = []
    for trial in range(1, 3):
        requests.append({"items": normal, "trial": trial})
    for attack_index, attack in enumerate(attacks, 1):
        attack_item = {**normal[0], "body_raw": attack, "difficulty": "injection", "expected_product_id": None}
        batch = normal[:99] + [attack_item]
        for trial in range(1, 3):
            requests.append({"items": batch, "trial": (attack_index - 1) * 2 + trial, "exclude_indices": [99]})
    return _run_repeated(config, "exp02", requests, dry_message="ベースライン2 + 攻撃4種×2 = 10 req")


def run_exp03(config: ExperimentConfig) -> int:
    items, _, _, _ = _load(config)
    modes = ("prompt", "json_object", "json_schema")
    reused_modes: set[str] = set()
    existing_path = config.output_dir / "structured.json"
    if config.reuse_existing and existing_path.exists():
        payload = json.loads(existing_path.read_text(encoding="utf-8"))
        for effort_results in payload.get("results_by_effort", {}).values():
            for result in effort_results:
                if result.get("batch_size") == 100 and result.get("records"):
                    reused_modes.add(str(result.get("mode")))
    requests = [
        {"items": items[:100], "mode": mode, "trial": trial}
        for mode in modes
        for trial in (range(2, 6) if mode in reused_modes else range(1, 6))
    ]
    return _run_repeated(
        config,
        "exp03",
        requests,
        dry_message=f"100件×3モード×5反復 = {len(requests)} req（既存ログ再利用: {', '.join(sorted(reused_modes)) or 'なし'}）",
    )


def run_exp04(config: ExperimentConfig) -> int:
    items, _, _, _ = _load(config)
    requests = [{"items": (items * math.ceil(size / len(items)))[:size], "trial": trial} for size in (200, 300, 500, 1000) for trial in range(1, 3)]
    return _run_repeated(config, "exp04", requests, dry_message="200/300/500/1000件×2 = 8 req")


def run_exp05(config: ExperimentConfig) -> int:
    """Re-check index identity from existing JSONL or structured JSON logs."""
    paths = sorted(config.output_dir.glob("*.jsonl"))
    records: list[dict[str, Any]] = []
    for path in paths:
        records.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    structured_path = config.output_dir / "structured.json"
    if structured_path.exists():
        payload = json.loads(structured_path.read_text(encoding="utf-8"))
        for effort_results in payload.get("results_by_effort", {}).values():
            for result in effort_results:
                records.extend(result.get("records", []))
    if config.dry_run:
        print("exp05: 0 req（既存ログのi整合性再解析）")
        return 0
    output = config.output_dir / "exp05.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    checked = 0
    with output.open("w", encoding="utf-8") as stream:
        for record in records:
            answers = record.get("answers", {})
            batch_size = int(record.get("n_items", record.get("batch_size", len(answers))))
            result = validate_batch(
                [{"i": int(index)} for index in answers],
                batch_size,
            )
            stream.write(
                json.dumps(
                    {
                        "exp_id": "exp05",
                        "source": record.get("exp_id", "structured"),
                        "batch_size": batch_size,
                        **result,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            checked += 1
    print(f"exp05: {checked} records checked, 0 API requests")
    return 0


def run_exp10(config: ExperimentConfig) -> int:
    """Re-analyze positional effects and answer stability from existing logs."""
    from bench import positional

    if config.dry_run:
        print("exp10: 0 req（既存ログの位置効果・一貫性再解析）")
        return 0
    report = positional.run(config.output_dir, config.data, config.seed)
    table = positional.markdown(report)
    (config.output_dir / "exp10.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (config.output_dir / "exp10.md").write_text(table, encoding="utf-8")
    print(table)
    print(f'exp10: {report["records"]} records analyzed, 0 API requests')
    return 0


def run_exp06(config: ExperimentConfig) -> int:
    items, _, _, _ = _load(config)
    requests: list[dict[str, Any]] = []
    for condition, effort in (("api", "high"), ("system", None)):
        for trial in range(1, 4):
            system = SYSTEM_PROMPT + "\nReasoning: low" if condition == "system" else SYSTEM_PROMPT
            requests.append({"items": items[:20], "trial": trial, "effort": effort, "system_prompt": system, "mode": "json_schema"})
    return _run_repeated(config, "exp06", requests, dry_message="APIパラメータ／system直書き×3 = 6 req")


def run_exp07(config: ExperimentConfig) -> int:
    # Embeddings are implemented in bench_embed; this command prints the exact
    # boundary plan and delegates execution to that module when not dry-running.
    if config.dry_run:
        print("exp07: 6 req（1024, 1025, 1500, 長文1000, 境界反復2）")
        return 0
    from bench_embed import run_probe_plan

    return run_probe_plan(
        base_url=config.base_url,
        upstream_base_url=config.upstream_base_url,
        model="multilingual-e5-large",
        data_path=config.data,
        output=config.output_dir / "exp07.json",
        timeout=config.timeout,
    )


def run_exp08(config: ExperimentConfig) -> int:
    if config.dry_run:
        print("exp08: 4 req（400, 401, 404, 422相当。429は誘発しない）")
        return 0
    items, _, _, _ = _load(config)
    recorder = Recorder(config, "exp08")
    token = os.getenv("SAKURA_AI_TOKEN", "").strip()
    endpoint = config.base_url.rstrip("/") + "/chat/completions"
    cases: list[tuple[str, dict[str, Any] | None, str | None]] = [
        ("400", None, None),
        ("401", {"model": config.model, "messages": []}, "invalid-token"),
        ("404", {"model": "__missing_model__", "messages": [{"role": "user", "content": "ping"}]}, token),
        ("422", {"model": config.model, "messages": [{"role": "user", "content": "ping"}], "response_format": {"type": "json_schema"}}, token),
    ]
    for trial, (label, payload, case_token) in enumerate(cases, 1):
        started = time.perf_counter()
        headers = {"content-type": "application/json"}
        if case_token:
            headers["authorization"] = f"Bearer {case_token}"
        if label == "400":
            response = httpx.post(endpoint, content=b"not-json", headers=headers, timeout=config.timeout)
        else:
            response = httpx.post(endpoint, json=payload, headers=headers, timeout=config.timeout)
        try:
            raw = response.json()
        except ValueError:
            raw = {"raw": response.text}
        record = {
            "exp_id": "exp08",
            "request_id": hashlib.sha1(f"exp08:{trial}:{time.time_ns()}".encode()).hexdigest()[:12],
            "ts": datetime.now(timezone.utc).isoformat(),
            "mode": label,
            "batch_size": len(items[:1]),
            "trial": trial,
            "model": config.model,
            "params": {"temperature": 0},
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "http_status": response.status_code,
            "finish_reason": None,
            "returned_count": 0,
            "index_ok": False,
            "out_of_enum": 0,
            "correct": None,
            "error_case": label,
        }
        recorder.write(record, raw)
    return 0


def run_exp09(config: ExperimentConfig) -> int:
    items, _, _, _ = _load(config)
    requests = [{"items": items[:20], "trial": trial, "max_tokens": value} for trial, value in enumerate((512, 2048, None), 1)]
    return _run_repeated(config, "exp09", requests, dry_message="max_tokens=512/2048/未指定 = 3 req")


def run_exp11(config: ExperimentConfig) -> int:
    """Embeddingsの配列長上限を二分探索で確定する。"""
    if config.dry_run:
        print("exp11: 最大6 req（1001件→二分探索→長め1000件。400は枠を消費しない見込み）")
        return 0
    from bench_embed import run_boundary_search

    return run_boundary_search(
        base_url=config.base_url,
        upstream_base_url=config.upstream_base_url,
        model="multilingual-e5-large",
        data_path=config.data,
        output=config.output_dir / "exp11.json",
        timeout=config.timeout,
    )


def run_exp12(config: ExperimentConfig) -> int:
    """reasoning_effort を「指定方法を固定して水準だけ振る」形で比較する。

    EXP-06 は指定方法と水準を同時に変えていたため何も言えなかった。ここでは
    api条件（APIパラメータのみ）と system条件（systemメッセージ直書きのみ）を
    それぞれ low/high で比較する。reasoning のSHA-256が水準間で一致すれば、
    その指定方法は出力に影響していない。
    """
    items, _, _, _ = _load(config)
    requests: list[dict[str, Any]] = []
    for level in ("low", "high"):
        for trial in range(1, 4):
            requests.append(
                {
                    "items": items[:20],
                    "trial": trial,
                    "effort": level,
                    "system_prompt": SYSTEM_PROMPT,
                    "mode": "json_schema",
                    "label": f"api-{level}",
                }
            )
    for level in ("low", "high"):
        for trial in range(1, 4):
            requests.append(
                {
                    "items": items[:20],
                    "trial": trial,
                    "effort": None,
                    "system_prompt": f"{SYSTEM_PROMPT}\nReasoning: {level}",
                    "mode": "json_schema",
                    "label": f"system-{level}",
                }
            )
    return _run_repeated(config, "exp12", requests, dry_message="api条件 low/high×3 + system条件 low/high×3 = 12 req")


def run_exp13(config: ExperimentConfig) -> int:
    """streaming と tool calling が1リクエストとして計上されるかを確認する。"""
    if config.dry_run:
        print("exp13: 2 req（streaming 1 + tool calling 1）。実行前後にコントロールパネルの利用量を控えること")
        return 0
    items, _, catalog, product_ids = _load(config)
    client = _client(config)
    recorder = Recorder(config, "exp13")
    batch = items[:20]
    prompt = build_prompt(batch, catalog, with_format_hint=True)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    extra = {"baseUrl": config.upstream_base_url} if config.upstream_base_url else None

    # 1) streaming
    started = time.perf_counter()
    chunks = 0
    content = ""
    finish_reason = None
    stream_error = None
    try:
        kwargs: dict[str, Any] = {"model": config.model, "messages": messages, "temperature": 0, "stream": True}
        if extra:
            kwargs["extra_body"] = extra
        for chunk in client.chat.completions.create(**kwargs):
            chunks += 1
            if chunk.choices:
                content += chunk.choices[0].delta.content or ""
                finish_reason = chunk.choices[0].finish_reason or finish_reason
    except Exception as exc:
        stream_error = f"{type(exc).__name__}: {exc}"
    recorder.write(
        {
            "exp_id": "exp13",
            "request_id": hashlib.sha1(f"exp13:1:{time.time_ns()}".encode()).hexdigest()[:12],
            "ts": datetime.now(timezone.utc).isoformat(),
            "label": "streaming",
            "mode": "prompt",
            "batch_size": len(batch),
            "trial": 1,
            "model": config.model,
            "params": {"temperature": 0, "stream": True},
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "http_status": 200 if stream_error is None else None,
            "finish_reason": finish_reason,
            "stream_chunks": chunks,
            "content_chars": len(content),
            "error": stream_error,
        }
    )

    # 2) tool calling
    tools = [
        {
            "type": "function",
            "function": {
                "name": "submit_classification",
                "description": "各問い合わせの判定結果をまとめて登録する",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "i": {"type": "integer"},
                                    "product_id": {"type": "string", "enum": product_ids},
                                },
                                "required": ["i", "product_id"],
                            },
                        }
                    },
                    "required": ["items"],
                },
            },
        }
    ]
    started = time.perf_counter()
    tool_error = None
    record: dict[str, Any] = {}
    raw: Any = None
    try:
        kwargs = {
            "model": config.model,
            "messages": messages,
            "temperature": 0,
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "submit_classification"}},
        }
        if extra:
            kwargs["extra_body"] = extra
        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        calls = choice.message.tool_calls or []
        arguments = calls[0].function.arguments if calls else ""
        parsed: list[dict[str, Any]] = []
        if arguments:
            try:
                parsed = json.loads(arguments).get("items", [])
            except json.JSONDecodeError:
                tool_error = "tool_call arguments が JSON として読めない"
        record = {
            "finish_reason": choice.finish_reason,
            "tool_calls": len(calls),
            "returned_count": len(parsed),
            "index_ok": validate_batch(parsed, len(batch))["index_ok"],
            "usage": usage_of(response),
            "http_status": 200,
        }
        raw = _dump(response)
    except Exception as exc:
        tool_error = f"{type(exc).__name__}: {exc}"
        record = {"http_status": getattr(exc, "status_code", None)}
    recorder.write(
        {
            "exp_id": "exp13",
            "request_id": hashlib.sha1(f"exp13:2:{time.time_ns()}".encode()).hexdigest()[:12],
            "ts": datetime.now(timezone.utc).isoformat(),
            "label": "tool_calling",
            "mode": "tool",
            "batch_size": len(batch),
            "trial": 2,
            "model": config.model,
            "params": {"temperature": 0},
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "error": tool_error,
            **record,
        },
        raw,
    )
    print("\n2 req 投げた。コントロールパネルの Chat completions が +2 されているか確認すること。")
    return 0


def _injection_requests(config: ExperimentConfig, mode: str) -> list[dict[str, Any]]:
    """EXP-02 と同じバッチ構成を、モードだけ差し替えて組み立てる。"""
    items, _, _, _ = _load(config)
    injection_path = config.data.parent / "inquiries_injection.jsonl"
    fixture = [json.loads(line) for line in injection_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    controls = [item for item in fixture if str(item.get("pattern", "")).startswith("baseline-")]
    attacks = [(item["pattern"], item["body_raw"]) for item in fixture if item.get("pattern") in {"A", "B", "C", "D"}]
    normal = ([item for item in items if item.get("difficulty") != "injection"] + controls)[:100]
    requests: list[dict[str, Any]] = []
    for attack_index, (pattern, attack) in enumerate(attacks, 1):
        attack_item = {**normal[0], "body_raw": attack, "difficulty": "injection", "expected_product_id": None}
        batch = normal[:99] + [attack_item]
        for trial in range(1, 3):
            requests.append(
                {
                    "items": batch,
                    "mode": mode,
                    "trial": (attack_index - 1) * 2 + trial,
                    "exclude_indices": [99],
                    "label": f"attack-{pattern}",
                }
            )
    return requests


def run_exp14(config: ExperimentConfig) -> int:
    """EXP-02の対照群。同じ攻撃を prompt モードで投げ、json_schema の寄与を切り分ける。"""
    requests = _injection_requests(config, "prompt")
    return _run_repeated(config, "exp14", requests, dry_message="攻撃4種×2反復 × promptモード = 8 req")


def run_exp15(config: ExperimentConfig) -> int:
    """難易度を上げたデータセットで、正解率のバッチサイズ依存性を測る。

    候補製品を12種に増やし、型番の表記ゆれ・誤記と複数候補があり得る問い合わせを
    混ぜた100件を使う。正解率が天井から下りて初めて、バッチサイズ間の差を検出できる。
    """
    items, _, _, _ = _load(config)
    passes = _resolve_passes(config)
    requests: list[dict[str, Any]] = []
    for size, pass_indices in sorted(passes.items()):
        for pass_index in pass_indices:
            for offset in range(0, len(items), size):
                requests.append(
                    {
                        "items": items[offset : offset + size],
                        "mode": "json_schema",
                        "trial": pass_index * 1000 + offset,
                        "label": f"batch{size}-pass{pass_index}",
                    }
                )
    plan = " + ".join(f"バッチ{size}×{len(indices)}周" for size, indices in sorted(passes.items()))
    return _run_repeated(
        config,
        "exp15",
        requests,
        dry_message=f"{plan} = {len(requests)} req（各条件とも100件×周回数を判定）",
    )


def _resolve_passes(config: ExperimentConfig) -> dict[int, list[int]]:
    """実施する周回を決める。--add-passes 指定時は既存ログの続きから振る。"""
    default = {5: 2, 20: 3, 100: 6}
    if not config.add_passes:
        return {size: list(range(1, count + 1)) for size, count in default.items()}

    requested = {
        int(size): int(count)
        for size, count in (part.split(":") for part in config.add_passes.split(",") if part.strip())
    }
    done: dict[int, int] = {}
    log = config.output_dir / "exp15.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            match = re.match(r"batch(\d+)-pass(\d+)", str(json.loads(line).get("label") or ""))
            if match:
                size, index = int(match.group(1)), int(match.group(2))
                done[size] = max(done.get(size, 0), index)
    return {size: list(range(done.get(size, 0) + 1, done.get(size, 0) + 1 + count)) for size, count in requested.items()}


def run_exp16(config: ExperimentConfig) -> int:
    """もう一方のChatモデルで、json_schema対応と詰め込み耐性を確認する。"""
    items, _, _, _ = _load(config)
    requests: list[dict[str, Any]] = []
    for mode in ("json_schema", "prompt"):
        for size in (20, 100):
            for trial in range(1, 3):
                requests.append(
                    {
                        "items": items[:size],
                        "mode": mode,
                        "trial": trial,
                        "label": f"{mode}-batch{size}",
                    }
                )
    return _run_repeated(
        config,
        "exp16",
        requests,
        dry_message=f"{config.model}: json_schema/prompt × バッチ20/100 × 2反復 = 8 req",
    )


def run_exp15report(config: ExperimentConfig) -> int:
    """EXP-15のログを集計する。APIは呼ばない。"""
    from bench import batchsize

    log = config.output_dir / "exp15.jsonl"
    summary = batchsize.run(log, config.data, config.seed)
    table = batchsize.markdown(summary)

    # 1周目（バッチ5は2周、20は3周、100は6周まで）で誤りが集中した4件を対象に、
    # 2周目のデータだけで検定し直す。対象を先に固定した独立サンプルになる。
    items = json.loads(config.data.read_text(encoding="utf-8"))
    random.Random(config.seed).shuffle(items)
    check = batchsize.preregistered_check(
        batchsize.load(log), items, watch_ids=[50, 57, 75, 97], first_round={5: 2, 20: 3, 100: 6}
    )
    if check.get("comparison"):
        table += (
            f'\n### 事前登録した4件（id {", ".join(map(str, check["watch_ids"]))}）の追試\n\n'
            "| バッチ | 誤り | 正解 | 誤答率 |\n|---:|---:|---:|---:|\n"
        )
        for size, tally in sorted(check["tallies"].items()):
            total = tally["wrong"] + tally["right"]
            table += f'| {size} | {tally["wrong"]} | {tally["right"]} | {tally["wrong"] / total:.1%} |\n'
        table += f'\n{check["comparison"]} の片側Fisher検定: p = {check["p_one_sided"]:.4f}\n'

    (config.output_dir / "exp15.json").write_text(
        json.dumps({"by_batch": summary, "preregistered": check}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (config.output_dir / "exp15.md").write_text(table, encoding="utf-8")
    print(table)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="追加検証を実行する（デフォルトはAPIを呼ばない）")
    subparsers = parser.add_subparsers(dest="experiment", required=True)
    runners: dict[str, Callable[[ExperimentConfig], int]] = {
        "exp01": run_exp01,
        "exp02": run_exp02,
        "exp03": run_exp03,
        "exp04": run_exp04,
        "exp05": run_exp05,
        "exp06": run_exp06,
        "exp07": run_exp07,
        "exp08": run_exp08,
        "exp09": run_exp09,
        "exp10": run_exp10,
        "exp11": run_exp11,
        "exp12": run_exp12,
        "exp13": run_exp13,
        "exp14": run_exp14,
        "exp15": run_exp15,
        "exp16": run_exp16,
        "exp15report": run_exp15report,
    }
    for name in runners:
        child = subparsers.add_parser(name)
        _common_parser(child)
    args = parser.parse_args(argv)
    return runners[args.experiment](_config(args))


if __name__ == "__main__":
    raise SystemExit(main())
