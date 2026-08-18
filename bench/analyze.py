from __future__ import annotations

"""Analyze JSONL experiment logs without making API requests."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def validate_batch(response_items: Iterable[dict[str, Any]], batch_size: int) -> dict[str, Any]:
    """Validate count and index identity, not just the number of returned items."""
    ids: list[Any] = [item.get("i") for item in response_items]
    integer_ids = [value for value in ids if isinstance(value, int) and not isinstance(value, bool)]
    return {
        "count_ok": len(ids) == batch_size,
        "index_ok": sorted(integer_ids) == list(range(batch_size)) and len(integer_ids) == len(ids),
        "duplicated": len(integer_ids) != len(set(integer_ids)),
        "out_of_range": sum(
            1
            for value in integer_ids
            if value < 0 or value >= batch_size
        )
        + sum(1 for value in ids if not isinstance(value, int) or isinstance(value, bool)),
    }


def load_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: log record must be an object")
            records.append(value)
    return records


def _median_range(values: list[float | int]) -> str:
    if not values:
        return "-"
    median = statistics.median(values)
    return f"{median:g} ({min(values):g}–{max(values):g})"


def summarize(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(str(record.get("exp_id", "unknown")), str(record.get("mode", "-")), int(record.get("batch_size", 0)))].append(record)

    summaries: list[dict[str, Any]] = []
    for (exp_id, mode, batch_size), group in sorted(groups.items()):
        latencies = [float(item["latency_ms"]) for item in group if item.get("latency_ms") is not None]
        accuracies = [float(item["accuracy"]) for item in group if item.get("accuracy") is not None]
        summaries.append(
            {
                "exp_id": exp_id,
                "mode": mode,
                "batch_size": batch_size,
                "trials": len(group),
                "latency_ms": _median_range(latencies),
                "accuracy": _median_range(accuracies),
                "returned_count": _median_range(
                    [int(item["returned_count"]) for item in group if item.get("returned_count") is not None]
                ),
                "index_failures": sum(not item.get("index_ok", False) for item in group),
                "finish_reasons": sorted({str(item.get("finish_reason")) for item in group}),
            }
        )
    return summaries


def markdown_table(summaries: Iterable[dict[str, Any]]) -> str:
    lines = [
        "| exp | mode | batch | trials | latency ms (median, min–max) | accuracy | index failures | finish_reason |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary['exp_id']} | {summary['mode']} | {summary['batch_size']} | {summary['trials']} | "
            f"{summary['latency_ms']} | {summary['accuracy']} | {summary['index_failures']} | "
            f"{', '.join(summary['finish_reasons']) or '-'} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JSONL検証ログをMarkdown表へ集計する")
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    table = markdown_table(summarize(load_records(args.paths))) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table, encoding="utf-8")
    print(table, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
