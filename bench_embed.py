from __future__ import annotations

"""embeddings の詰め込み限界と、E5プレフィックスの扱いを確認する。

1. input 配列に何件まで詰め込めるか（成功可否・エラー本文・レイテンシ・usage）
2. `query: ` プレフィックスがAPI側で自動付与されるか（付与されるなら cosine が 1.0 になるはず）

無料枠の消費は「投げた回数」なので、--sizes の要素数 + 1（プレフィックス確認）だけ消費する。
実行前後にコントロールパネルの利用量を控えて突き合わせること。
失敗したリクエストが計上されるかどうかも、その差分で分かる。
"""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

DEFAULT_BASE_URL = "https://api.ai.sakura.ad.jp/v1"


def create_client(base_url: str, timeout: float) -> OpenAI:
    token = os.getenv("SAKURA_AI_TOKEN", "").strip()
    if not token:
        raise SystemExit("SAKURA_AI_TOKEN が設定されていません")
    return OpenAI(api_key=token, base_url=base_url, timeout=timeout)


def make_inputs(count: int, prefix: str, source: list[str]) -> list[str]:
    """実データに近い長さの文字列を、必要数だけ循環させて用意する。"""
    return [f"{prefix}{source[index % len(source)]}" for index in range(count)]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def probe(client: OpenAI, model: str, texts: list[str], upstream_base_url: str | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        kwargs: dict[str, Any] = {"model": model, "input": texts, "encoding_format": "base64"}
        if upstream_base_url:
            kwargs["extra_body"] = {"baseUrl": upstream_base_url}
        response = client.embeddings.create(**kwargs)
    except Exception as exc:
        return {
            "n_inputs": len(texts),
            "ok": False,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "status_code": getattr(exc, "status_code", None),
        }
    elapsed_ms = (time.perf_counter() - started) * 1000
    data = list(getattr(response, "data", []) or [])
    usage = getattr(response, "usage", None)
    return {
        "n_inputs": len(texts),
        "ok": True,
        "returned": len(data),
        "elapsed_ms": round(elapsed_ms, 1),
        "ms_per_item": round(elapsed_ms / len(texts), 2),
        "usage": usage.model_dump() if hasattr(usage, "model_dump") else (usage or {}),
        "chars": sum(len(text) for text in texts),
    }


def check_prefix(client: OpenAI, model: str, upstream_base_url: str | None = None) -> dict[str, Any]:
    """`X` と `query: X` が同一ベクトルなら、API側がプレフィックスを吸収していることになる。"""
    kwargs: dict[str, Any] = {"model": model, "input": ["X", "query: X"]}
    if upstream_base_url:
        kwargs["extra_body"] = {"baseUrl": upstream_base_url}
    response = client.embeddings.create(**kwargs)
    vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
    similarity = cosine(vectors[0], vectors[1])
    return {
        "similarity": similarity,
        "auto_prefix": similarity > 0.9999,
        "dim": len(vectors[0]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="embeddings の配列上限とE5プレフィックスを確認する")
    parser.add_argument("--base-url", default=os.getenv("SAKURA_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--upstream-base-url", default=None, help="Proxy使用時の上流baseUrl")
    parser.add_argument("--model", default="multilingual-e5-large")
    parser.add_argument("--data", default="data/inquiries.json")
    parser.add_argument("--sizes", default="100,200,500,1000,2000")
    parser.add_argument("--prefix", default="query: ")
    parser.add_argument("--skip-prefix-check", action="store_true")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--output", default="results/embed.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    sizes = [int(size) for size in args.sizes.split(",") if size.strip()]
    source = [item["body_raw"] for item in json.loads(Path(args.data).read_text(encoding="utf-8"))]
    estimate = len(sizes) + (0 if args.skip_prefix_check else 1)

    print(f"接続先 {args.base_url} / モデル {args.model}")
    print(f"サイズ {sizes} を1回ずつ + プレフィックス確認 → embeddingsリクエスト消費見積もり: {estimate} req\n")
    if args.dry_run:
        for size in sizes:
            texts = make_inputs(size, args.prefix, source)
            print(f"  {size}件 / 合計{sum(len(text) for text in texts)}文字 / 先頭: {texts[0][:40]}...")
        return 0

    client = create_client(args.base_url, args.timeout)
    results = []
    for size in sizes:
        result = probe(client, args.model, make_inputs(size, args.prefix, source), args.upstream_base_url)
        results.append(result)
        if result["ok"]:
            print(
                f'  {size:>5}件 OK  返却{result["returned"]}件 {result["elapsed_ms"]:.0f}ms '
                f'({result["ms_per_item"]}ms/件) tokens={result["usage"].get("prompt_tokens")}'
            )
        else:
            print(f'  {size:>5}件 NG  {result["error_type"]} status={result["status_code"]}\n        {result["error"][:300]}')

    largest = max((result["n_inputs"] for result in results if result["ok"]), default=0)
    failures = [result for result in results if not result["ok"]]
    print(f"\n成功した最大件数: {largest}件")

    prefix_result = None
    if not args.skip_prefix_check:
        prefix_result = check_prefix(client, args.model, args.upstream_base_url)
        verdict = "自動付与あり" if prefix_result["auto_prefix"] else "自動付与なし（アプリ側で付ける必要がある）"
        print(f'`X` と `query: X` の cosine = {prefix_result["similarity"]!r} → {verdict}')

    print(f"\n投げた回数: {estimate} / うち失敗: {len(failures)}")
    print("→ コントロールパネルの利用量が実行前より何増えたかを確認すること。")
    print(f"   {estimate - len(failures)} 増なら失敗リクエストは計上されない、{estimate} 増なら計上される。")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "base_url": args.base_url,
                "model": args.model,
                "max_ok": largest,
                "requests_sent": estimate,
                "failures": len(failures),
                "prefix_check": prefix_result,
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {output}")
    return 0


def run_probe_plan(
    *,
    base_url: str,
    upstream_base_url: str | None,
    model: str,
    data_path: Path,
    output: Path,
    timeout: float,
) -> int:
    """Run the six-request EXP-07 boundary plan."""
    source = [item["body_raw"] for item in json.loads(data_path.read_text(encoding="utf-8"))]
    client = create_client(base_url, timeout)
    cases: list[tuple[str, list[str]]] = [
        ("1024-short", make_inputs(1024, "query: ", source)),
        ("1025-short", make_inputs(1025, "query: ", source)),
        ("1500-short", make_inputs(1500, "query: ", source)),
        ("1000-long", make_inputs(1000, "query: " + ("長文。" * 1200), source)),
        ("1024-repeat", make_inputs(1024, "query: ", source)),
        ("1025-repeat", make_inputs(1025, "query: ", source)),
    ]
    results: list[dict[str, Any]] = []
    for label, texts in cases:
        result = probe(client, model, texts, upstream_base_url)
        result["case"] = label
        result["model"] = model
        results.append(result)
        print(f"{label}: {'OK' if result['ok'] else 'NG'}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"model": model, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def run_boundary_search(
    *,
    base_url: str,
    upstream_base_url: str | None,
    model: str,
    data_path: Path,
    output: Path,
    timeout: float,
    max_requests: int = 6,
) -> int:
    """EXP-11: 短文入力の配列長上限を二分探索で確定する。

    EXP-07 までに 1,000件=OK / 1,024件=400 まで分かっている。まず 1,001件を
    投げ、落ちれば上限はちょうど1,000で確定する（1リクエスト）。通れば
    1,002..1,023 を二分探索する。

    最後に「1件あたりを長くした1,000件」を1回投げ、1,024件の失敗が
    配列長由来かトークン総量由来かを切り分ける。
    """
    source = [item["body_raw"] for item in json.loads(data_path.read_text(encoding="utf-8"))]
    client = create_client(base_url, timeout)
    results: list[dict[str, Any]] = []
    sent = 0

    def attempt(count: int, label: str, prefix: str = "query: ") -> dict[str, Any]:
        nonlocal sent
        result = probe(client, model, make_inputs(count, prefix, source), upstream_base_url)
        result["case"] = label
        result["model"] = model
        results.append(result)
        sent += 1
        status = "OK" if result["ok"] else f'NG {result.get("status_code")}'
        print(f'  {label}: {count}件 → {status}')
        return result

    low, high = 1000, 1024  # low は成功既知、high は失敗既知
    first = attempt(1001, "boundary-1001")
    if first["ok"]:
        low = 1001
        while high - low > 1 and sent < max_requests - 1:
            mid = (low + high) // 2
            if attempt(mid, f"boundary-{mid}")["ok"]:
                low = mid
            else:
                high = mid
    else:
        high = 1001

    # 1件あたりを長く（ただし512トークン未満）した1,000件。通れば上限は
    # トークン総量ではなく配列長だと言い切れる。
    long_text = "自動化ラインの更新について詳細な資料の送付を希望します。" * 12
    long_result = attempt(1000, "1000-medium-long", prefix=f"query: {long_text} ")

    determined = low if high - low == 1 else None
    print(f"\n投げた回数: {sent} / うち失敗: {sum(1 for r in results if not r['ok'])}")
    if determined:
        print(f"短文入力の配列長上限: {determined}件（{determined + 1}件は400）")
    else:
        print(f"上限は {low} 件以上 {high} 件未満まで絞り込み（予算 {max_requests} req 内）")
    print(
        "1件あたりを長くした1,000件: "
        + ("OK → 上限は配列長" if long_result["ok"] else f'NG {long_result.get("status_code")} → トークン量の影響あり')
    )
    print("→ コントロールパネルの利用量の増分を確認すること。")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "model": model,
                "max_ok": determined or low,
                "boundary_determined": determined,
                "requests_sent": sent,
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
