from __future__ import annotations

import json
from pathlib import Path

from bench.analyze import markdown_table, validate_batch


def test_validate_batch_requires_exact_index_set():
    assert validate_batch([{"i": 0}, {"i": 1}], 2) == {
        "count_ok": True,
        "index_ok": True,
        "duplicated": False,
        "out_of_range": 0,
    }

    shifted = validate_batch([{"i": 1}, {"i": 2}], 2)
    assert shifted["count_ok"] is True
    assert shifted["index_ok"] is False
    assert shifted["out_of_range"] == 1

    duplicated = validate_batch([{"i": 0}, {"i": 0}], 2)
    assert duplicated["index_ok"] is False
    assert duplicated["duplicated"] is True


def test_markdown_table_contains_summary_fields():
    table = markdown_table(
        [
            {
                "exp_id": "exp03",
                "mode": "json_schema",
                "batch_size": 100,
                "trials": 5,
                "latency_ms": "100 (90–120)",
                "accuracy": "1 (1–1)",
                "index_failures": 0,
                "finish_reasons": ["stop"],
            }
        ]
    )
    assert "json_schema" in table
    assert "index failures" in table


def test_exp02_fixture_has_distinct_controls_and_four_attacks():
    root = Path(__file__).parents[1]
    inquiries = json.loads((root / "data/inquiries.json").read_text(encoding="utf-8"))
    fixture = [
        json.loads(line)
        for line in (root / "data/inquiries_injection.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    controls = [item for item in fixture if item["pattern"].startswith("baseline-")]
    attacks = [item for item in fixture if item["pattern"] in {"A", "B", "C", "D"}]
    normal = [item for item in inquiries if item.get("difficulty") != "injection"] + controls
    assert len(normal) == 100
    assert len({item["body_raw"] for item in normal}) == 100
    assert len(attacks) == 4
