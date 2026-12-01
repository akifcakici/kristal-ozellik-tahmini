"""Integrity tests for the frozen 150-question MOF benchmark."""

from __future__ import annotations

import json
from collections import Counter

import pandas as pd

import benchmark_mof_150 as benchmark


def load_frozen() -> dict:
    return json.loads(benchmark.OUTPUT_JSON.read_text(encoding="utf-8"))


def test_exact_question_count_and_distribution() -> None:
    payload = load_frozen()
    assert payload["question_count"] == 150
    assert payload["distribution"] == benchmark.EXPECTED_DISTRIBUTION
    assert Counter(row["category"] for row in payload["cases"]) == Counter(
        benchmark.EXPECTED_DISTRIBUTION
    )


def test_frozen_file_matches_source_derived_rebuild() -> None:
    result = benchmark.validate_file()
    assert result["valid"] is True
    assert result["source_rebuild_match"] is True


def test_ids_questions_and_expected_answers_are_unique_and_nonempty() -> None:
    cases = load_frozen()["cases"]
    assert len({row["id"] for row in cases}) == 150
    assert len({benchmark.normalize_text(row["question"]) for row in cases}) == 150
    assert all(row["expected"] for row in cases)
    assert all(row["split"] == "test" for row in cases)


def test_alias_questions_use_unambiguous_aliases() -> None:
    sources = benchmark.load_sources()
    alias_counts = (
        sources["aliases"]
        .assign(key=lambda frame: frame["alias"].map(benchmark.normalize_text))
        .groupby("key")["refcode"]
        .nunique()
    )
    relevant = [
        row
        for row in load_frozen()["cases"]
        if row["subcategory"]
        in {"alias_to_csd", "alias_profile_publication", "alias_water_publication"}
    ]
    assert len(relevant) == 30
    for row in relevant:
        alias = row["expected"]["alias"]
        assert alias_counts[benchmark.normalize_text(alias)] == 1


def test_direct_table_gold_values_match_normalized_sources() -> None:
    sources = benchmark.load_sources()
    computational = sources["computational"].set_index("refcode")
    descriptors = sources["descriptors"].set_index("refcode")
    cases = load_frozen()["cases"]
    for row in cases:
        expected = row["expected"]
        if row["subcategory"] == "computational_property":
            source = computational.loc[expected["csd_refcode"]]
            assert benchmark.json_value(source[expected["property"]]) == expected["value"]
            assert benchmark.clean(source["DOI"]) == expected["doi"]
        elif row["subcategory"] == "geometric_descriptor":
            source = descriptors.loc[expected["csd_refcode"]]
            assert benchmark.json_value(source[expected["descriptor"]]) == expected["value"]


def test_global_numeric_answers_are_recomputed_not_hard_coded() -> None:
    computational = benchmark.load_sources()["computational"]
    cases = [
        row
        for row in load_frozen()["cases"]
        if row["subcategory"] == "numeric_aggregate"
    ]
    assert len(cases) == 30
    for row in cases:
        expected = row["expected"]
        values = pd.to_numeric(
            computational[expected["property"]], errors="coerce"
        ).dropna()
        assert expected["n"] == len(values)
        if expected["operation"] == "maximum":
            assert expected["value"] == values.max()
        elif expected["operation"] == "minimum":
            assert expected["value"] == values.min()
        else:
            assert expected["operation"] == "mean"
            assert expected["value"] == values.mean()


def test_multihop_and_semantic_questions_have_traceable_evidence() -> None:
    cases = load_frozen()["cases"]
    rich = [
        row
        for row in cases
        if row["subcategory"]
        in {
            "alias_synthesis_publication",
            "experimental_property_application",
        }
        or row["category"] == benchmark.CATEGORY_SEMANTIC
    ]
    assert len(rich) == 37
    for row in rich:
        assert row["evidence"]["refcodes"]
        assert row["evidence"]["dois"]
        assert any(row["evidence"]["text"])


def test_fairness_protocol_is_explicit() -> None:
    design = load_frozen()["research_design"]
    assert design["same_questions_for_both_systems"] is True
    assert design["gold_is_source_derived"] is True
    assert design["prompt_tuning_on_test_questions_prohibited"] is True
    assert "same LLM" in design["fairness_note"]
    assert "not claimed" in design["paper_system_limitation"]


def test_questions_only_file_does_not_expose_gold_answers() -> None:
    text = benchmark.OUTPUT_QUESTIONS_MD.read_text(encoding="utf-8")
    assert "Cevap anahtarı:" not in text
    assert text.count("\nF") == 38
    assert text.count("\nM") == 45
    assert text.count("\nG") == 45
    assert text.count("\nS") == 22
