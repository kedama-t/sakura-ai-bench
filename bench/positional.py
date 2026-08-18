from __future__ import annotations

"""EXP-10: バッチ内の位置効果と判定の一貫性を、既存ログから再解析する。

APIリクエストを一切消費しない。既存の results/*.jsonl に記録された answers
（index → product_id）を、入力側の並び（seed固定シャッフル）と突き合わせて
次の3点を集計する。

1. 位置効果      : バッチ内の相対位置（十分位）ごとの正解率
2. バッチ内一貫性: 同じ問い合わせが1リクエスト内に複数回出るとき、判定が割れるか
3. 試行間一貫性  : 同じ条件を反復したとき、同じ位置の判定が試行間で割れるか
"""

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

BUCKETS = 10


def load_items(data_path: Path, seed: int) -> list[dict[str, Any]]:
    """実験時と同じ並びを再現する。experiments._load と同じ手順。"""
    items = json.loads(data_path.read_text(encoding="utf-8"))
    random.Random(seed).shuffle(items)
    return items


def sequence_for(items: list[dict[str, Any]], batch_size: int, pool: int = 100) -> list[dict[str, Any]]:
    """バッチサイズ分の入力列を復元する。100件を超える分は先頭から巡回する。"""
    base = items[:pool]
    repeats = -(-batch_size // len(base))
    return (base * repeats)[:batch_size]


def _answers(record: dict[str, Any]) -> dict[int, Any]:
    return {int(index): value for index, value in (record.get("answers") or {}).items()}


def positional_accuracy(records: list[dict[str, Any]], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """十分位ごとに正解数／評価数を積み上げる。"""
    correct = [0] * BUCKETS
    total = [0] * BUCKETS
    for record in records:
        sequence = sequence_for(items, int(record["batch_size"]))
        for index, value in _answers(record).items():
            if index >= len(sequence):
                continue
            expected = sequence[index]["expected_product_id"]
            if expected is None:
                continue
            bucket = min(BUCKETS - 1, index * BUCKETS // len(sequence))
            total[bucket] += 1
            correct[bucket] += int(value == expected)
    return [
        {
            "bucket": f"{i * 100 // BUCKETS}–{(i + 1) * 100 // BUCKETS}%",
            "evaluated": total[i],
            "correct": correct[i],
            "accuracy": (correct[i] / total[i]) if total[i] else None,
        }
        for i in range(BUCKETS)
    ]


def within_batch_consistency(records: list[dict[str, Any]], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """1リクエスト内に同じ問い合わせが複数回出るケースで、判定が割れたかを見る。"""
    rows: list[dict[str, Any]] = []
    for record in records:
        batch_size = int(record["batch_size"])
        sequence = sequence_for(items, batch_size)
        if batch_size <= 100:
            continue
        by_id: dict[int, list[Any]] = defaultdict(list)
        answers = _answers(record)
        for index, value in answers.items():
            if index < len(sequence):
                by_id[int(sequence[index]["id"])].append(value)
        split = {
            item_id: sorted(set(values))
            for item_id, values in by_id.items()
            if len(set(values)) > 1
        }
        rows.append(
            {
                "exp_id": record.get("exp_id"),
                "mode": record.get("mode"),
                "batch_size": batch_size,
                "trial": record.get("trial"),
                "repeats": batch_size // 100,
                "inquiries": len(by_id),
                "split_inquiries": len(split),
                "split_detail": split,
                "wrong": sum(
                    1
                    for index, value in answers.items()
                    if index < len(sequence)
                    and sequence[index]["expected_product_id"] is not None
                    and value != sequence[index]["expected_product_id"]
                ),
            }
        )
    return rows


def across_trial_consistency(records: list[dict[str, Any]], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同一条件の反復間で、同じ位置の判定が一致するかを見る。"""
    groups: dict[tuple[Any, Any, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(record.get("exp_id"), record.get("mode"), int(record["batch_size"]))].append(record)

    rows: list[dict[str, Any]] = []
    for (exp_id, mode, batch_size), group in sorted(groups.items(), key=lambda kv: str(kv[0])):
        if len(group) < 2:
            continue
        sequence = sequence_for(items, batch_size)
        positions = range(min(batch_size, len(sequence)))
        disagreed = 0
        evaluated = 0
        for index in positions:
            values = [_answers(record).get(index) for record in group]
            if any(value is None for value in values):
                continue
            evaluated += 1
            disagreed += int(len(set(values)) > 1)
        accuracies = [record["accuracy"] for record in group if record.get("accuracy") is not None]
        rows.append(
            {
                "exp_id": exp_id,
                "mode": mode,
                "batch_size": batch_size,
                "trials": len(group),
                "positions_compared": evaluated,
                "positions_disagreed": disagreed,
                "disagree_rate": (disagreed / evaluated) if evaluated else None,
                "accuracy_median": statistics.median(accuracies) if accuracies else None,
                "accuracy_min": min(accuracies) if accuracies else None,
                "accuracy_max": max(accuracies) if accuracies else None,
            }
        )
    return rows


def markdown(report: dict[str, Any]) -> str:
    lines = ["### 位置効果（バッチ内の相対位置ごとの正解率）", "", "| 位置 | 評価数 | 正解 | 正解率 |", "|---|---:|---:|---:|"]
    for row in report["positional"]:
        rate = f'{row["accuracy"]:.2%}' if row["accuracy"] is not None else "-"
        lines.append(f'| {row["bucket"]} | {row["evaluated"]} | {row["correct"]} | {rate} |')

    lines += ["", "### バッチ内一貫性（同じ問い合わせが1リクエストに複数回出るケース）", "", "| exp | batch | trial | 出現回数 | 判定が割れた問い合わせ | 誤り件数 |", "|---|---:|---:|---:|---:|---:|"]
    for row in report["within_batch"]:
        lines.append(
            f'| {row["exp_id"]} | {row["batch_size"]} | {row["trial"]} | {row["repeats"]} | '
            f'{row["split_inquiries"]} / {row["inquiries"]} | {row["wrong"]} |'
        )

    lines += ["", "### 試行間一貫性", "", "| exp | mode | batch | 反復 | 比較位置 | 不一致 | 不一致率 | 正解率 中央値(最小–最大) |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in report["across_trials"]:
        rate = f'{row["disagree_rate"]:.2%}' if row["disagree_rate"] is not None else "-"
        if row["accuracy_median"] is None:
            accuracy = "-"
        else:
            accuracy = f'{row["accuracy_median"]:.1%} ({row["accuracy_min"]:.1%}–{row["accuracy_max"]:.1%})'
        lines.append(
            f'| {row["exp_id"]} | {row["mode"]} | {row["batch_size"]} | {row["trials"]} | '
            f'{row["positions_compared"]} | {row["positions_disagreed"]} | {rate} | {accuracy} |'
        )
    return "\n".join(lines) + "\n"


def run(output_dir: Path, data_path: Path, seed: int, sources: tuple[str, ...] = ("exp03", "exp04")) -> dict[str, Any]:
    items = load_items(data_path, seed)
    records: list[dict[str, Any]] = []
    for name in sources:
        path = output_dir / f"{name}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("answers"):
                records.append(record)
    if not records:
        raise FileNotFoundError(f"{output_dir} に answers 付きのログがありません")
    return {
        "records": len(records),
        "positional": positional_accuracy(records, items),
        "within_batch": within_batch_consistency(records, items),
        "across_trials": across_trial_consistency(records, items),
    }
