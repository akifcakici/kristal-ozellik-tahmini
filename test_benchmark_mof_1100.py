from __future__ import annotations

import asyncio
import json
from collections import Counter

import benchmark_mof_1100 as benchmark
from compare_mof_150_fair import GraphRAGEvidenceProvider, StructuredEvidenceProvider, compare_value


def load_frozen() -> dict:
    return json.loads(benchmark.OUTPUT_JSON.read_text(encoding="utf-8"))


def test_1100_count_distributions_styles_and_unique_questions() -> None:
    payload = load_frozen()
    assert payload["question_count"] == 1100
    assert Counter(row["category"] for row in payload["cases"]) == Counter(benchmark.EXPECTED_DISTRIBUTION)
    assert Counter(row["access_scope"] for row in payload["cases"]) == Counter(benchmark.EXPECTED_ACCESS_DISTRIBUTION)
    assert Counter(row["subcategory"] for row in payload["cases"][600:]) == Counter(benchmark.EXPECTED_NEW_STYLES)
    assert len({row["id"] for row in payload["cases"]}) == 1100
    assert len({benchmark.base.normalize_text(row["question"]) for row in payload["cases"]}) == 1100


def test_original_600_cases_are_preserved_exactly() -> None:
    payload = load_frozen()
    original = json.loads(benchmark.BASE_JSON.read_text(encoding="utf-8"))
    assert payload["cases"][:600] == original["cases"]
    assert payload["base_benchmark"]["cases_sha256"] == original["cases_sha256"]


def test_frozen_1100_file_matches_source_derived_rebuild() -> None:
    frozen = load_frozen()
    rebuilt = benchmark.build_payload()
    assert rebuilt["cases_sha256"] == frozen["cases_sha256"]
    assert rebuilt["cases"] == frozen["cases"]


def test_structured_control_reproduces_every_source_answerable_gold() -> None:
    payload = load_frozen()
    provider = StructuredEvidenceProvider()
    checked = 0
    for row in payload["cases"]:
        operation = row["query_plan"]["structured_query"]["operation"]
        if operation == "no_structured_match":
            continue
        predicted = provider.query(row)
        assert compare_value(row["expected"], predicted, field="", scoring=row["scoring"]), row["id"]
        checked += 1
    assert checked == 939


def test_new_semantic_cases_are_cross_evidence_text_only_questions() -> None:
    payload = load_frozen()
    extension = [row for row in payload["cases"][600:] if row["category"] == benchmark.CATEGORY_SEMANTIC]
    assert len(extension) == 73
    assert Counter(row["subcategory"] for row in extension) == Counter({
        "literature_clue_to_other_property": 25,
        "application_clue_to_synthesis": 18,
        "synthesis_clue_to_property": 30,
    })
    assert all(row["access_scope"] == "text_only" for row in extension)
    assert all(row["query_plan"]["structured_query"]["operation"] == "no_structured_match" for row in extension)
    assert all(row["evidence"]["text"] for row in extension)
    assert all("neighborhood" in row["query_plan"]["structured_kg_control"].casefold() for row in extension)


def test_all_330_global_questions_reduce_from_graphrag_reports() -> None:
    payload = load_frozen()
    global_cases = [row for row in payload["cases"] if row["category"] == benchmark.CATEGORY_GLOBAL]

    async def verify() -> list[str]:
        provider = GraphRAGEvidenceProvider()
        failures: list[str] = []
        for row in global_cases:
            _, metadata = await provider.global_context(row["question"])
            if not metadata["report_reduction"].get("applied"):
                failures.append(row["id"])
        return failures

    assert asyncio.run(verify()) == []
    assert len(global_cases) == 330
