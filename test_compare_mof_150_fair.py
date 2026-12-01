"""Unit tests for the matched-condition 150-question evaluator."""

from __future__ import annotations

import copy

import compare_mof_150_fair as comparison
import benchmark_mof_150 as benchmark


def sample_case() -> dict:
    return {
        "id": "X001",
        "category": "single_hop_factoid",
        "subcategory": "sample",
        "question": "Örnek soru",
        "expected": {
            "csd_refcode": "BOSHIC",
            "value": 2198.0,
            "unit": "m²/g",
            "dois": ["10.1000/ABC", "10.1000/DEF"],
        },
        "evidence": {
            "source_tables": ["test"],
            "refcodes": ["BOSHIC"],
            "dois": ["10.1000/ABC", "10.1000/DEF"],
        },
        "scoring": {
            "required_fields": ["csd_refcode", "value", "unit", "dois"],
            "numeric_fields": ["value"],
            "unordered_fields": ["dois"],
            "numeric_relative_tolerance": 1e-6,
        },
        "query_plan": {"graphrag": "local"},
        "access_scope": "structured",
    }


def test_unicode_units_numeric_and_unordered_lists_compare_fairly() -> None:
    case = sample_case()
    row = {
        "prediction": {
            "answerable": True,
            "csd_refcode": "boshic",
            "value": "2198.0000",
            "unit": "m2/g",
            "dois": ["10.1000/def", "10.1000/abc"],
        },
        "parse_error": None,
        "seconds": 1.0,
        "evidence": {},
    }
    result = comparison.score_case(case, row)
    assert result["exact"] is True
    assert result["field_accuracy"] == 1.0
    assert result["numeric_correct"] == 1
    assert result["doi_correct"] == 1


def test_one_wrong_field_fails_exact_but_preserves_partial_score() -> None:
    case = sample_case()
    row = {
        "prediction": {
            "answerable": True,
            "csd_refcode": "BOSHIC",
            "value": 2000,
            "unit": "m²/g",
            "dois": ["10.1000/ABC", "10.1000/DEF"],
        },
        "parse_error": None,
        "seconds": 1.0,
        "evidence": {},
    }
    result = comparison.score_case(case, row)
    assert result["exact"] is False
    assert result["correct_fields"] == 3
    assert result["field_accuracy"] == 0.75


def test_empty_source_fields_accept_null_or_not_stored() -> None:
    scoring = {"numeric_fields": [], "unordered_fields": []}
    assert comparison.compare_value("", None, field="condition", scoring=scoring)
    assert comparison.compare_value(
        "", "not stored", field="condition", scoring=scoring
    )


def test_numeric_string_with_unit_is_not_rejected_as_type_error() -> None:
    scoring = {"numeric_fields": ["value"], "unordered_fields": [], "numeric_relative_tolerance": 1e-6}
    assert comparison.compare_value(1.25, "1.25 eV", field="value", scoring=scoring)


def test_operation_synonyms_are_canonicalized_but_wrong_operations_fail() -> None:
    scoring = {"numeric_fields": [], "unordered_fields": []}
    assert comparison.compare_value("maximum", "max", field="operation", scoring=scoring)
    assert comparison.compare_value("mean", "average", field="operation", scoring=scoring)
    assert not comparison.compare_value("minimum", "maximum", field="operation", scoring=scoring)


def test_semantic_property_label_and_value_with_unit_are_canonicalized() -> None:
    scoring = {"numeric_fields": [], "unordered_fields": [], "numeric_relative_tolerance": 1e-6}
    assert comparison.compare_value("CO2 Uptake", "CO2 alım", field="property", scoring=scoring)
    assert comparison.compare_value("44.1", "44.1 cm3 g-1", field="property_value", scoring=scoring)


def test_numbered_citation_prefix_is_format_only_for_doi() -> None:
    scoring = {"numeric_fields": [], "unordered_fields": ["dois"]}
    assert comparison.compare_value(
        ["10.1023/A:1015139012938"],
        ["1:10.1023/A:1015139012938"],
        field="dois",
        scoring=scoring,
    )


def test_strict_json_exact_is_separate_from_canonical_correctness() -> None:
    case = sample_case()
    row = {
        "prediction": {
            "answerable": True,
            "csd_refcode": "boshic",
            "value": "2198 m2/g",
            "unit": "m²/g",
            "dois": ["10.1000/ABC", "10.1000/DEF"],
        },
        "parse_error": None,
        "evidence": {},
    }
    result = comparison.score_case(case, row)
    assert result["exact"] is True
    assert result["strict_json_exact"] is False


def test_local_context_focus_keeps_linked_rows_and_drops_distractors() -> None:
    class Mention:
        surface = "ULMOF-1"
        kind = "alias"
        canonical_refcodes = ("AHEMOQ",)

    class Link:
        matched = True
        ambiguous = False
        canonical_refcodes = ("AHEMOQ",)
        mentions = (Mention(),)

    raw = "MOF::OTHER | wrong\nALIAS::ULMOF-1::AHEMOQ | DOI 10.1/example\nMOF::AHEMOQ | value=2.4"
    focused = comparison.GraphRAGEvidenceProvider._focus_local_context(
        "question", raw, Link()
    )
    assert "ULMOF-1" in focused and "MOF::AHEMOQ" in focused
    assert "MOF::OTHER" not in focused


def test_response_schema_contains_types_not_gold_values() -> None:
    case = sample_case()
    schema_text = str(comparison.response_schema(case))
    assert "BOSHIC" not in schema_text
    assert "2198" not in schema_text
    assert "10.1000" not in schema_text
    assert set(comparison.response_schema(case)["required"]) == {
        "answerable",
        *case["expected"],
    }


def test_structured_context_executes_source_query_and_never_reads_gold() -> None:
    provider = comparison.StructuredEvidenceProvider()
    case = benchmark.build_payload()["cases"][0]
    evidence, metadata = provider.get(case)
    changed_gold = copy.deepcopy(case)
    changed_gold["expected"] = {"fabricated": "THIS MUST NEVER REACH EVIDENCE"}
    changed_evidence, _ = provider.get(changed_gold)
    assert evidence.startswith("SOURCE-VERIFIED STRUCTURED QUERY RESULT")
    assert evidence == changed_evidence
    assert "THIS MUST NEVER REACH EVIDENCE" not in evidence
    assert metadata["gold_used_as_evidence"] is False


def test_all_structured_query_specs_reproduce_gold_without_using_gold() -> None:
    provider = comparison.StructuredEvidenceProvider()
    for case in benchmark.build_payload()["cases"]:
        result = provider.query(case)
        if case["access_scope"] == "text_only":
            assert result == {}
        else:
            assert comparison.normalized_structure(result) == comparison.normalized_structure(case["expected"]), case["id"]


def test_evidence_diagnostics_find_target_codes_and_dois() -> None:
    case = sample_case()
    result = comparison.evidence_diagnostics(
        case, "CSD BOSHIC is supported by DOI 10.1000/ABC and 10.1000/DEF."
    )
    assert result["target_refcode_recall"] == 1.0
    assert result["target_doi_recall"] == 1.0


def test_aggregate_metrics_keep_exact_and_field_accuracy_separate() -> None:
    rows = [
        {
            "exact": True,
            "correct_fields": 4,
            "field_count": 4,
            "numeric_correct": 1,
            "numeric_count": 1,
            "doi_correct": 1,
            "doi_count": 1,
            "schema_valid": True,
            "seconds": 1.0,
            "target_refcode_recall": 1.0,
            "target_doi_recall": 1.0,
            "literal_field_coverage": 1.0,
        },
        {
            "exact": False,
            "correct_fields": 3,
            "field_count": 4,
            "numeric_correct": 0,
            "numeric_count": 1,
            "doi_correct": 1,
            "doi_count": 1,
            "schema_valid": True,
            "seconds": 2.0,
            "target_refcode_recall": 1.0,
            "target_doi_recall": 1.0,
            "literal_field_coverage": 0.75,
        },
    ]
    result = comparison.aggregate_scores(rows)
    assert result["exact_accuracy"] == 0.5
    assert result["field_accuracy"] == 7 / 8
    assert result["numeric_accuracy"] == 0.5
    assert result["doi_accuracy"] == 1.0


def test_exact_mcnemar_uses_paired_question_outcomes() -> None:
    left = {"cases": [{"id": "A", "exact": True}, {"id": "B", "exact": False}]}
    right = {"cases": [{"id": "A", "exact": False}, {"id": "B", "exact": False}]}
    result = comparison.exact_mcnemar(left, right)
    assert result["structured_only_correct"] == 1
    assert result["graphrag_only_correct"] == 0
    assert result["two_sided_exact_p"] == 1.0


def test_wrong_doi_is_not_hidden_by_case_or_order_normalization() -> None:
    case = sample_case()
    bad = copy.deepcopy(case["expected"])
    bad["dois"] = ["10.1000/ABC", "10.1000/XYZ"]
    assert not comparison.compare_value(
        case["expected"]["dois"],
        bad["dois"],
        field="dois",
        scoring=case["scoring"],
    )
