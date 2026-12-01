from __future__ import annotations

import json
import asyncio
from collections import Counter

import benchmark_mof_600 as benchmark
from compare_mof_150_fair import (
    GraphRAGEvidenceProvider,
    StructuredEvidenceProvider,
    compare_value,
)


def load_frozen() -> dict:
    return json.loads(benchmark.OUTPUT_JSON.read_text(encoding="utf-8"))


def test_600_count_distribution_and_unique_questions() -> None:
    payload = load_frozen()
    assert payload["question_count"] == 600
    assert Counter(row["category"] for row in payload["cases"]) == Counter(
        benchmark.EXPECTED_DISTRIBUTION
    )
    assert len({row["id"] for row in payload["cases"]}) == 600
    assert len({benchmark.base.normalize_text(row["question"]) for row in payload["cases"]}) == 600


def test_original_150_cases_are_preserved_exactly() -> None:
    payload = load_frozen()
    original = json.loads(benchmark.BASE_JSON.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in payload["cases"]}
    assert all(by_id[row["id"]] == row for row in original["cases"])
    assert payload["base_benchmark"]["cases_sha256"] == original["cases_sha256"]


def test_frozen_600_file_matches_source_derived_rebuild() -> None:
    frozen = load_frozen()
    rebuilt = benchmark.build_payload()
    assert rebuilt["cases_sha256"] == frozen["cases_sha256"]
    assert rebuilt["cases"] == frozen["cases"]


def test_structured_control_reproduces_all_answerable_gold_without_reading_gold() -> None:
    payload = load_frozen()
    provider = StructuredEvidenceProvider()
    checked = 0
    for row in payload["cases"]:
        operation = row["query_plan"]["structured_query"]["operation"]
        if operation == "no_structured_match":
            continue
        predicted = provider.query(row)
        assert compare_value(
            row["expected"], predicted, field="", scoring=row["scoring"]
        ), row["id"]
        checked += 1
    assert checked == 512


def test_semantic_extension_uses_unique_unstructured_records() -> None:
    payload = load_frozen()
    extension = [
        row for row in payload["cases"]
        if row["category"] == benchmark.CATEGORY_SEMANTIC
        and int(row["id"][1:]) > 22
    ]
    assert len(extension) == 66
    assert len({row["expected"]["csd_refcode"] for row in extension}) == 66
    assert all(row["access_scope"] == "text_only" for row in extension)
    assert all(row["query_plan"]["structured_query"]["operation"] == "no_structured_match" for row in extension)


def test_all_180_global_questions_reduce_from_graphrag_reports() -> None:
    payload = load_frozen()
    global_cases = [
        row for row in payload["cases"]
        if row["category"] == benchmark.CATEGORY_GLOBAL
    ]

    async def verify() -> list[str]:
        provider = GraphRAGEvidenceProvider()
        failures: list[str] = []
        for row in global_cases:
            _, metadata = await provider.global_context(row["question"])
            if not metadata["report_reduction"].get("applied"):
                failures.append(row["id"])
        return failures

    assert asyncio.run(verify()) == []
    assert len(global_cases) == 180
