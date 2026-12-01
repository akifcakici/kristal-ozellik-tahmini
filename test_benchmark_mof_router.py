import benchmark_mof_router as router


def case(subcategory: str, category: str = "single_hop_factoid") -> dict:
    return {"id": "X001", "subcategory": subcategory, "category": category, "question": "örnek"}


def test_intents_are_non_exclusive() -> None:
    primary, flags = router.intent_labels(case("pairwise_mof_comparison", "multi_hop_relational"))
    assert primary == "comparison"
    assert flags == ["comparison", "multi_hop"]


def test_cross_property_has_priority_over_multihop() -> None:
    primary, flags = router.intent_labels(case("alias_cross_profile_join", "multi_hop_relational"))
    assert primary == "cross_property"
    assert "multi_hop" in flags


def test_split_is_stable() -> None:
    value = case("computational_property")
    assert router.deterministic_split(value) == router.deterministic_split(value)


def test_question_features_do_not_read_gold() -> None:
    value = case("computational_property")
    value["question"] = "CSD ABCDEF icin en yuksek iki ozelligi karsilastir"
    features = router.question_features(value)
    assert features["comparison_cue"] == 1.0
    assert features["aggregation_cue"] == 1.0


def test_safe_router_sends_aggregation_to_structured() -> None:
    row = {
        "question": "En yuksek band gap degerine sahip MOF hangisidir?",
        "expected": {"value": 1.0},
        "methods": {router.SYSTEM_GRAPH: {"prediction": {"answerable": True, "value": 1.0}, "parse_error": None}},
    }
    assert router.safe_router_choice(row) == (router.SYSTEM_STRUCTURED, "aggregation_to_structured")


def test_safe_router_keeps_complete_graph_answer() -> None:
    row = {
        "question": "CSD ABCDEF için yoğunluk nedir?",
        "expected": {"value": 1.0},
        "methods": {router.SYSTEM_GRAPH: {"prediction": {"answerable": True, "value": 1.0}, "parse_error": None}},
    }
    assert router.safe_router_choice(row) == (router.SYSTEM_GRAPH, "graph_default")


def test_safe_router_does_not_use_unvalidated_hyde_fallback() -> None:
    row = {
        "question": "Bu yayin ve sentez aciklamasinda tanimlanan MOF hangisidir?",
        "expected": {"csd_refcode": "ABCDEF", "doi": "10.1/example"},
        "methods": {
            router.SYSTEM_GRAPH: {
                "prediction": {"answerable": True, "csd_refcode": "ABCDEF", "doi": None},
                "parse_error": None,
            }
        },
    }
    assert router.safe_router_choice(row) == (router.SYSTEM_STRUCTURED, "incomplete_graph_to_structured")


def test_hyde_is_a_full_router_candidate() -> None:
    assert router.SYSTEM_HYDE in router.METHODS
    assert router.SHORT[router.SYSTEM_HYDE] == "HyDE"


def test_hyde_identifier_extraction_preserves_mof_aliases() -> None:
    values = router.DenseSparseRetriever._query_identifiers(
        "DUT-49(Cu) ve 'PCN-200-ac' için CSD ABCDEF kaydını karşılaştır"
    )
    normalized = {router.fair.normalized_text(value) for value in values}
    assert router.fair.normalized_text("DUT-49(Cu)") in normalized
    assert router.fair.normalized_text("PCN-200-ac") in normalized
    assert router.fair.normalized_text("ABCDEF") in normalized


def test_hyde_v2_uses_separate_checkpoint_name() -> None:
    assert router.SYSTEM_HYDE == "hyde_v2_context_qwen"
