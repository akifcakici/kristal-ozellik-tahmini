import json
from pathlib import Path

import pytest

import router_policy_v5 as policy


def route_case(question: str = "CSD ABCDEF için yoğunluk nedir?") -> policy.RouteCase:
    return policy.RouteCase(
        question=question,
        required_fields=("csd_refcode", "value"),
        scoring={
            "required_fields": ["csd_refcode", "value"],
            "numeric_fields": ["value"],
            "unordered_fields": [],
            "numeric_relative_tolerance": 1e-6,
        },
    )


def row(csd: str = "ABCDEF", value=1.25, *, complete: bool = True) -> dict:
    prediction = {"answerable": True, "csd_refcode": csd, "value": value}
    if not complete:
        prediction["value"] = None
    return {"prediction": prediction, "parse_error": None, "evidence": {}}


def methods(**overrides: dict) -> dict[str, dict]:
    values = {method: row() for method in policy.METHODS}
    values.update(overrides)
    return values


def test_all_five_methods_are_router_candidates() -> None:
    assert set(policy.METHODS) == {
        policy.SYSTEM_VECTOR,
        policy.SYSTEM_HYBRID,
        policy.SYSTEM_HYDE,
        policy.SYSTEM_GRAPH,
        policy.SYSTEM_STRUCTURED,
    }


def test_semantic_question_selects_corroborating_hybrid() -> None:
    case = route_case("Bu yayın ve sentez açıklamasındaki MOF hangisidir?")
    decision = policy.choose_method(case, methods())
    assert decision.method == policy.SYSTEM_HYBRID
    assert decision.equivalent_to_baseline is True


def test_non_equivalent_candidate_cannot_replace_baseline() -> None:
    case = route_case()
    values = methods(
        **{
            policy.SYSTEM_HYDE: row("WRONGX", 9.0),
            policy.SYSTEM_HYBRID: row("WRONGX", 9.0),
            policy.SYSTEM_VECTOR: row("WRONGX", 9.0),
        }
    )
    decision = policy.choose_method(case, values)
    assert decision.method == policy.SYSTEM_GRAPH


def test_numeric_string_is_canonically_equivalent() -> None:
    case = route_case()
    values = methods(**{policy.SYSTEM_HYDE: row(value="1.2500")})
    decision = policy.choose_method(case, values)
    assert decision.method == policy.SYSTEM_HYDE


def test_aggregation_preserves_structured_baseline() -> None:
    case = route_case("Tüm MOF'ların ortalama yoğunluğu nedir?")
    decision = policy.choose_method(case, methods())
    assert decision.method == policy.SYSTEM_STRUCTURED
    assert decision.examined_candidates == ()


def test_gold_derived_evidence_diagnostics_are_ignored() -> None:
    case = route_case("Bu yayın ve sentez açıklamasındaki MOF hangisidir?")
    values = methods()
    first = policy.choose_method(case, values)
    values[policy.SYSTEM_HYBRID]["evidence"] = {
        "target_refcode_recall": 0.0,
        "literal_field_coverage": 0.0,
        "field_literal_hits": {"csd_refcode": False, "value": False},
    }
    second = policy.choose_method(case, values)
    assert first == second


def test_checkpoint_audits_conflicting_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    rows = [
        {"id": "X1", "system": policy.SYSTEM_VECTOR, **row(value=1.0)},
        {"id": "X1", "system": policy.SYSTEM_VECTOR, **row(value=2.0)},
    ]
    path.write_text("\n".join(json.dumps(value) for value in rows) + "\n", encoding="utf-8")
    index, audit = policy.load_checkpoint_index(
        path,
        system=policy.SYSTEM_VECTOR,
        expected_ids=["X1"],
        canonicalization="last",
    )
    assert index["X1"]["prediction"]["value"] == 2.0
    assert audit.duplicate_ids == 1
    assert audit.conflicting_duplicate_ids == 1
    with pytest.raises(ValueError, match="Duplicate checkpoint IDs"):
        policy.load_checkpoint_index(
            path,
            system=policy.SYSTEM_VECTOR,
            canonicalization="reject",
        )
