from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench.batchsize import summarize, wilson
from bench.positional import positional_accuracy, sequence_for, within_batch_consistency

ROOT = Path(__file__).parents[1]


def _items(count: int) -> list[dict[str, object]]:
    return [
        {"id": index + 1, "expected_product_id": f"p{index % 3}", "difficulty": "spec", "distractor_product_id": "px"}
        for index in range(count)
    ]


def test_sequence_repeats_the_first_hundred():
    items = _items(150)
    sequence = sequence_for(items, 250)
    assert len(sequence) == 250
    assert sequence[0]["id"] == sequence[100]["id"] == sequence[200]["id"]
    # 100件を超える分は先頭から巡回するので、101件目以降は使われない
    assert all(item["id"] <= 100 for item in sequence)


def test_positional_accuracy_locates_a_failing_position():
    items = _items(100)
    answers = {str(index): f"p{index % 3}" for index in range(100)}
    answers["95"] = "wrong"
    buckets = positional_accuracy([{"batch_size": 100, "answers": answers}], items)
    assert sum(bucket["evaluated"] for bucket in buckets) == 100
    assert buckets[9]["correct"] == 9
    assert all(bucket["correct"] == 10 for bucket in buckets[:9])


def test_within_batch_consistency_flags_a_split_verdict():
    items = _items(100)
    sequence = sequence_for(items, 200)
    answers = {str(index): sequence[index]["expected_product_id"] for index in range(200)}
    answers["100"] = "flipped"  # index 0 と同じ問い合わせなのに別の答え
    rows = within_batch_consistency([{"exp_id": "t", "batch_size": 200, "trial": 1, "answers": answers}], items)
    assert rows[0]["split_inquiries"] == 1
    assert rows[0]["inquiries"] == 100


def test_wilson_interval_stays_below_one_at_perfect_score():
    low, high = wilson(100, 100)
    assert high == pytest.approx(1.0)
    assert 0.9 < low < 1.0


def test_summarize_maps_trial_offset_back_to_absolute_index():
    items = _items(100)
    # batch 5 の2周目、オフセット10。ローカルindex 0 は絶対index 10。
    record = {
        "label": "batch5-pass2",
        "trial": 2010,
        "latency_ms": 100.0,
        "index_ok": True,
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        "answers": {"0": "p1", "1": "p2", "2": "p0", "3": "p1", "4": "p2"},
    }
    summary = summarize([record], items)
    assert summary[5]["judged"] == 5
    assert summary[5]["correct"] == 5


def test_hard_dataset_labels_are_valid_and_distractors_differ():
    items = json.loads((ROOT / "data/inquiries_hard.json").read_text(encoding="utf-8"))
    products = {p["id"] for p in json.loads((ROOT / "data/products_hard.json").read_text(encoding="utf-8"))}
    assert len(items) == 100
    assert len({item["id"] for item in items}) == 100
    for item in items:
        assert item["expected_product_id"] in products
        assert item["distractor_product_id"] in products
        assert item["distractor_product_id"] != item["expected_product_id"]
        assert item["core"] in item["body_raw"]
