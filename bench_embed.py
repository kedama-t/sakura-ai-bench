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


def probe(client: OpenAI, model: str, texts: list[str]) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        response = client.embeddings.create(model=model, input=texts, encoding_format="base64")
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


def check_prefix(client: OpenAI, model: str) -> dict[str, Any]:
    """`X` と `query: X` が同一ベクトルなら、API側がプレフィックスを吸収していることになる。"""
    response = client.embeddings.create(model=model, input=["X", "query: X"])
    vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
    similarity = cosine(vectors[0], vectors[1])
    return {
        "similarity": similarity,
        "auto_prefix": similarity > 0.9999,
        "dim": len(vectors[0]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="embeddings の配列上限とE5プレフィックスを確認する")
    parser.add_argument("--base-url", default=os.getenv("SAKURA_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default="multilingual-e5-large")
    parser.add_argument("--data", default="data/inquiries.json")
    parser.add_argument("--sizes", default="100,200,500,1000,2000")
    parser.add_argument("--prefix", default="query: ")
    parser.add_argument("--skip-prefix-check", action="store_true")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--output", default="results/embed.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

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
        result = probe(client, args.model, make_inputs(size, args.prefix, source))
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
        prefix_result = check_prefix(client, args.model)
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


if __name__ == "__main__":
    raise SystemExit(main())
