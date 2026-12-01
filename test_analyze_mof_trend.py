from __future__ import annotations

from collections import Counter

import analyze_mof_trend as trend


def synthetic_payload() -> dict:
    cases = []
    categories = ["single_hop_factoid", "multi_hop_relational", "global_aggregation_trend", "semantic_unstructured"]
    for index in range(600):
        cases.append({
            "id": f"T{index:03d}",
            "category": categories[index % len(categories)],
            "access_scope": "text_only" if index % 10 == 0 else "structured",
            "exact": index % 3 != 0,
            "correct_fields": 2 if index % 3 != 0 else 1,
            "field_count": 2,
        })
    graphrag = [{**row, "exact": index % 4 != 0, "correct_fields": 2 if index % 4 != 0 else 1} for index, row in enumerate(cases)]
    return {
        "question_count": 600,
        "benchmark": "synthetic.json",
        "benchmark_cases_sha256": "test",
        "model": "test",
        "systems": {
            "structured_context_qwen": {"cases": cases, "by_category": {}},
            "graphrag_context_qwen": {"cases": graphrag, "by_category": {}},
        },
    }


def synthetic_1100_payload() -> dict:
    payload = synthetic_payload()
    structured = payload["systems"]["structured_context_qwen"]["cases"]
    graphrag = payload["systems"]["graphrag_context_qwen"]["cases"]
    categories = ["single_hop_factoid", "multi_hop_relational", "global_aggregation_trend", "semantic_unstructured"]
    for index in range(600, 1100):
        row = {
            "id": f"U{index:04d}",
            "category": categories[index % len(categories)],
            "access_scope": "text_only" if index % 10 == 0 else "structured",
            "exact": index % 3 != 0,
            "correct_fields": 2 if index % 3 != 0 else 1,
            "field_count": 2,
        }
        structured.append(row)
        graphrag.append({**row, "exact": index % 4 != 0, "correct_fields": 2 if index % 4 != 0 else 1})
    payload["question_count"] = 1100
    return payload


def test_stratified_samples_have_requested_size_and_are_unique() -> None:
    cases = synthetic_payload()["systems"]["structured_context_qwen"]["cases"]
    for size in trend.SAMPLE_SIZES:
        ids = trend.stratified_sample_ids(cases, size, 42 + size)
        assert len(ids) == size
        assert len(set(ids)) == size


def test_stratum_allocation_sums_to_requested_total() -> None:
    counts = {"a": 152, "b": 180, "c": 180, "d": 88}
    for size in trend.SAMPLE_SIZES:
        allocation = trend.allocate_strata(size, counts)
        assert sum(allocation.values()) == size
        assert all(allocation[key] <= counts[key] for key in counts)


def test_build_trend_is_deterministic_and_contains_full_600_point() -> None:
    payload = synthetic_payload()
    first = trend.build_trend(payload, repeats=20, seed=7)
    second = trend.build_trend(payload, repeats=20, seed=7)
    assert first == second
    assert [row["sample_size"] for row in first["points"]] == trend.SAMPLE_SIZES
    assert [row["sample_size"] for row in first["cumulative_points"]] == trend.SAMPLE_SIZES
    assert first["points"][-1]["repeats"] == 1
    assert "<svg" in trend.svg_chart(first)


def test_1100_trend_adds_diversity_extension_points_and_cumulative_series() -> None:
    result = trend.build_trend(synthetic_1100_payload(), repeats=5, seed=11)
    assert [row["sample_size"] for row in result["points"]] == trend.SAMPLE_SIZES_1100
    assert [row["sample_size"] for row in result["cumulative_points"]] == trend.SAMPLE_SIZES_1100
    assert result["points"][-1]["repeats"] == 1
    assert result["cumulative_points"][-1]["repeats"] == 1
