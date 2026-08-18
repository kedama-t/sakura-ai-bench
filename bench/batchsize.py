from __future__ import annotations

"""EXP-15: バッチサイズ別の正解率を、検定に耐える形で集計する。

正解率が天井に張り付いていると差が検出できないため、難易度を上げたデータセットで
測り直す。各バッチサイズについて、判定した件数（リクエスト数ではない）を分母に
Wilsonの95%信頼区間を出し、区間が重なるかどうかで劣化の有無を判断する。
"""

import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

LABEL = re.compile(r"batch(\d+)-pass(\d+)")


def wilson(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """正解率の95%信頼区間。正解率が1.0付近でも壊れないWilson法を使う。"""
    if total == 0:
        return (0.0, 0.0)
    phat = correct / total
    denominator = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, center - margin), min(1.0, center + margin))


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(records: list[dict[str, Any]], items: list[dict[str, Any]]) -> dict[str, Any]:
    by_batch: dict[int, dict[str, Any]] = defaultdict(
        lambda: {
            "requests": 0,
            "judged": 0,
            "correct": 0,
            "index_failures": 0,
            "truncated": 0,
            "latency": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_chars": 0,
            "by_difficulty": defaultdict(lambda: [0, 0]),
            "distractor_errors": 0,
            "errors": defaultdict(int),
        }
    )
    for record in records:
        match = LABEL.match(str(record.get("label") or ""))
        if not match:
            continue
        size = int(match.group(1))
        bucket = by_batch[size]
        bucket["requests"] += 1
        bucket["latency"].append(float(record["latency_ms"]))
        usage = record.get("usage") or {}
        bucket["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        bucket["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        bucket["reasoning_chars"] += int(record.get("reasoning_chars") or 0)
        bucket["index_failures"] += int(not record.get("index_ok", False))
        bucket["truncated"] += int(record.get("finish_reason") not in (None, "stop"))

        # trial は pass*1000 + オフセット。データ側の絶対indexへ戻す。
        offset = int(record["trial"]) % 1000
        for local_index, value in (record.get("answers") or {}).items():
            item = items[offset + int(local_index)]
            expected = item["expected_product_id"]
            bucket["judged"] += 1
            hit = int(value == expected)
            bucket["correct"] += hit
            counts = bucket["by_difficulty"][item["difficulty"]]
            counts[0] += hit
            counts[1] += 1
            if not hit:
                bucket["errors"][item["id"]] += 1
                if value == item.get("distractor_product_id"):
                    bucket["distractor_errors"] += 1

    summary: dict[str, Any] = {}
    for size, bucket in sorted(by_batch.items()):
        low, high = wilson(bucket["correct"], bucket["judged"])
        summary[size] = {
            "requests": bucket["requests"],
            "judged": bucket["judged"],
            "correct": bucket["correct"],
            "accuracy": bucket["correct"] / bucket["judged"] if bucket["judged"] else None,
            "ci95": [low, high],
            "index_failures": bucket["index_failures"],
            "truncated": bucket["truncated"],
            "latency_median_ms": statistics.median(bucket["latency"]) if bucket["latency"] else None,
            "ms_per_item": sum(bucket["latency"]) / bucket["judged"] if bucket["judged"] else None,
            "tokens_per_item": (bucket["prompt_tokens"] + bucket["completion_tokens"]) / bucket["judged"]
            if bucket["judged"]
            else None,
            "reasoning_chars_per_item": bucket["reasoning_chars"] / bucket["judged"] if bucket["judged"] else None,
            "distractor_errors": bucket["distractor_errors"],
            "by_difficulty": {
                key: {"correct": value[0], "total": value[1], "accuracy": value[0] / value[1] if value[1] else None}
                for key, value in sorted(bucket["by_difficulty"].items())
            },
            "top_errors": sorted(bucket["errors"].items(), key=lambda kv: -kv[1])[:8],
        }
    return summary


def markdown(summary: dict[int, dict[str, Any]]) -> str:
    lines = [
        "### バッチサイズ別の正解率（難易度を上げたデータセット・製品12種）",
        "",
        "| バッチ | req | 判定件数 | 正解率 | 95%信頼区間 | 誤りのうち別製品への言及に引かれたもの | index不整合 | 打ち切り | ms/件 | tok/件 | reasoning字/件 |",
        "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for size, row in sorted(summary.items()):
        low, high = row["ci95"]
        wrong = row["judged"] - row["correct"]
        lines.append(
            f'| {size} | {row["requests"]} | {row["judged"]} | {row["accuracy"]:.1%} | '
            f'{low:.1%}–{high:.1%} | {row["distractor_errors"]}/{wrong} | {row["index_failures"]} | '
            f'{row["truncated"]} | {row["ms_per_item"]:.0f} | {row["tokens_per_item"]:.0f} | '
            f'{row["reasoning_chars_per_item"]:.0f} |'
        )

    difficulties = sorted({key for row in summary.values() for key in row["by_difficulty"]})
    lines += ["", "### 難易度カテゴリ別の正解率", "", "| バッチ | " + " | ".join(difficulties) + " |", "|---:|" + "---:|" * len(difficulties)]
    for size, row in sorted(summary.items()):
        cells = []
        for key in difficulties:
            entry = row["by_difficulty"].get(key)
            cells.append(f'{entry["accuracy"]:.1%} ({entry["correct"]}/{entry["total"]})' if entry else "-")
        lines.append(f"| {size} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def fisher_exact_greater(a: int, b: int, c: int, d: int) -> float:
    """2×2表の片側p値。scipyを持ち込まずに済ませる。

    [[a, b], [c, d]] は [[小バッチの誤り, 小バッチの正解], [大バッチの誤り, 大バッチの正解]]。
    「大バッチのほうが誤りやすい」を対立仮説とした片側検定。
    """
    row1, row2 = a + b, c + d
    col1 = a + c
    total = row1 + row2

    def hypergeom(k: int) -> float:
        return (
            math.comb(row1, k) * math.comb(row2, col1 - k) / math.comb(total, col1)
            if 0 <= k <= row1 and 0 <= col1 - k <= row2
            else 0.0
        )

    return sum(hypergeom(k) for k in range(0, a + 1))


def preregistered_check(
    records: list[dict[str, Any]],
    items: list[dict[str, Any]],
    watch_ids: list[int],
    first_round: dict[int, int],
) -> dict[str, Any]:
    """1周目で特定した「落としやすい件」を、2周目のデータだけで検定し直す。

    1周目は誤ったものを事後に選んでいるので検定にならない。2周目は対象を
    先に固定した独立サンプルなので、片側Fisher検定にかけられる。
    first_round は {バッチサイズ: 1周目の最終pass番号}。
    """
    tallies: dict[int, dict[str, int]] = defaultdict(lambda: {"wrong": 0, "right": 0})
    watch = set(watch_ids)
    for record in records:
        match = LABEL.match(str(record.get("label") or ""))
        if not match:
            continue
        size, pass_index = int(match.group(1)), int(match.group(2))
        if pass_index <= first_round.get(size, 0):
            continue
        offset = int(record["trial"]) % 1000
        for local_index, value in (record.get("answers") or {}).items():
            item = items[offset + int(local_index)]
            if item["id"] not in watch:
                continue
            key = "right" if value == item["expected_product_id"] else "wrong"
            tallies[size][key] += 1

    sizes = sorted(tallies)
    result: dict[str, Any] = {"watch_ids": sorted(watch), "tallies": {size: dict(tallies[size]) for size in sizes}}
    if len(sizes) >= 2:
        small, large = sizes[0], sizes[-1]
        result["comparison"] = f"batch{small} vs batch{large}"
        result["p_one_sided"] = fisher_exact_greater(
            tallies[small]["wrong"], tallies[small]["right"], tallies[large]["wrong"], tallies[large]["right"]
        )
    return result


def run(log: Path, data: Path, seed: int) -> dict[str, Any]:
    import random

    items = json.loads(data.read_text(encoding="utf-8"))
    random.Random(seed).shuffle(items)
    return summarize(load(log), items)
