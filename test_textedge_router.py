from pathlib import Path

from textedge_router.audit import audit_splits
from textedge_router.canonicalize import canonicalize_splits
from textedge_router.calibration import (
    CalibrationCase,
    assert_validation_non_regression,
    exact_one_sided_sign_test,
    fit_intent_policy,
)
from textedge_router.benchmark import build_split_benchmark
from textedge_router.lexical_predictor import retrieval_query
from textedge_router.index import build_index, lexical_search, lookup_material
from textedge_router.policy import Intent, Method, plan_query
from textedge_router.protocol import ExperimentProtocol, freeze_protocol
from textedge_router.composition import fractional_composition, parse_formula, weighted_jaccard
from textedge_router.fusion_validation import calibration_mask
from textedge_router.qa_experts import (
    property_from_question, reciprocal_rank_fusion, weighted_reciprocal_rank_fusion,
)
from textedge_router.qa_validation import typed_equal
from textedge_router.hyde_generator import validate_hypothesis_response
from textedge_router.prediction_router_v2 import _feature_frame
from textedge_router.robust_split import build_robust_splits
from textedge_router.ood_holdout import build_all_ood_holdouts
from textedge_router.ood_evaluate import evaluate_ood_subset
from textedge_router.subset_predictions import subset_prediction_artifacts
from textedge_router.mp_enrichment import write_enriched_splits
from textedge_router.mp_robocrys_enrichment import write_enriched_features
from textedge_router.confirmation_audit import audit_confirmation_input
from textedge_router.research_analysis import analyze
from textedge_router.split_keys import composition_key, prototype_key, space_group_key


SAMPLES = Path("external/LLM-Prop/data/samples")


def sample_paths() -> dict[str, Path]:
    return {
        "train": SAMPLES / "textedge_prop_mp22_train.csv",
        "validation": SAMPLES / "textedge_prop_mp22_valid.csv",
        "test": SAMPLES / "textedge_prop_mp22_test.csv",
    }


def test_plans_do_not_need_expected_answers():
    assert plan_query("What is the band gap of mp-759684?").candidates[0] is Method.STRUCTURED
    assert plan_query("What is the average band gap?").intent is Intent.AGGREGATION
    assert plan_query("Compare band gap and volume for these crystals").intent is Intent.COMPARISON
    unseen = plan_query("Predict the band gap of this new crystal", material_is_indexed=False)
    assert unseen.candidates[0] is Method.LLM_PROP


def test_sample_audit_has_disjoint_ids():
    report = audit_splits(sample_paths(), chunksize=100)
    assert report["total_rows"] == 70
    assert report["cross_split"]["leakage_free_ids"] is True


def test_batched_index_and_lookup(tmp_path):
    database = tmp_path / "textedge.sqlite"
    counts = build_index(sample_paths(), database, chunksize=100)
    assert counts == {"train": 50, "validation": 10, "test": 10}
    material = lookup_material(database, "mp-759684")
    assert material is not None
    assert material["properties"]["band_gap"] == 0.0
    hits = lexical_search(database, '"space group"', limit=3)
    assert len(hits) == 3
    train_hits = lexical_search(database, '"space group"', limit=3, split="train")
    assert train_hits and all(hit["split"] == "train" for hit in train_hits)


def test_canonical_protocols_are_created(tmp_path):
    manifest = canonicalize_splits(sample_paths(), tmp_path / "protocols")
    assert manifest["paper_compatible"]["train"]["written_rows"] == 50
    assert manifest["leakage_clean"]["test"]["written_rows"] == 10


def test_challenger_requires_paired_validation_evidence():
    cases = []
    for i in range(40):
        graph_correct = i < 20
        hybrid_correct = i < 30
        cases.append(
            CalibrationCase(
                str(i), Intent.SEMANTIC,
                {Method.GRAPH: graph_correct, Method.HYBRID: hybrid_correct},
            )
        )
    baseline = {intent: Method.GRAPH for intent in Intent}
    candidates = {Intent.SEMANTIC: (Method.HYBRID,)}
    decisions = fit_intent_policy(cases, baseline_by_intent=baseline, candidates_by_intent=candidates)
    assert decisions[Intent.SEMANTIC].selected is Method.HYBRID
    assert decisions[Intent.SEMANTIC].activated is True
    assert_validation_non_regression(decisions)


def test_small_apparent_gain_is_not_activated():
    cases = [
        CalibrationCase(str(i), Intent.SEMANTIC, {Method.GRAPH: i != 0, Method.HYBRID: True})
        for i in range(10)
    ]
    baseline = {intent: Method.GRAPH for intent in Intent}
    decisions = fit_intent_policy(
        cases,
        baseline_by_intent=baseline,
        candidates_by_intent={Intent.SEMANTIC: (Method.HYBRID,)},
    )
    assert decisions[Intent.SEMANTIC].selected is Method.GRAPH
    assert exact_one_sided_sign_test(1, 0) == 0.5


def test_balanced_benchmark_keeps_gold_separate():
    rows = build_split_benchmark(sample_paths()["validation"], "validation", per_intent=2)
    assert len(rows) == 12
    assert {row["intent"] for row in rows} == {
        "direct_lookup", "semantic", "comparison", "aggregation", "cross_property", "multi_hop"
    }
    assert all("expected" in row and "expected" not in row["required_fields"] for row in rows)


def test_lexical_prediction_query_contains_formula_evidence():
    query = retrieval_query("NaCl", "NaCl crystallizes in the cubic space group")
    assert "na" in query and "cl" in query and "cubic" in query


def test_protocol_separates_retrieval_from_prediction(tmp_path):
    source = tmp_path / "validation.csv"
    source.write_text("material_id\nmp-1\n", encoding="utf-8")
    output = tmp_path / "protocol.json"
    artifact = freeze_protocol(output, {"validation": source})
    assert artifact["retrieval_task"] != artifact["prediction_task"]
    assert artifact["test_labels_available_to_router"] is False
    assert artifact["prediction_retrieval_corpus_splits"] == ("train",)
    assert output.is_file()


def test_protocol_defaults_do_not_claim_unmeasured_gain():
    assert ExperimentProtocol().no_claim_before_validation is True


def test_formula_parser_supports_groups_and_fractions():
    assert parse_formula("Ca3(PO4)2") == {"Ca": 3.0, "P": 2.0, "O": 8.0}
    composition = fractional_composition("NaCl")
    assert composition == {"Na": 0.5, "Cl": 0.5}
    assert weighted_jaccard(composition, composition) == 1.0


def test_robust_split_keys_are_scale_and_element_invariant_where_intended():
    assert composition_key("Na2Cl2") == composition_key("NaCl")
    description = "NaCl crystallizes in the cubic Fm-3m space group."
    assert space_group_key(description) == "fm-3m"
    assert prototype_key("NaCl", description) == prototype_key(
        "KBr", "KBr crystallizes in the cubic Fm-3m space group."
    )
    from textedge_router.split_keys import prototype_core_key
    assert prototype_core_key("NaCl", description) == prototype_core_key(
        "KBr", "KBr crystallizes in the cubic Fm-3m space group."
    )


def test_robust_splits_are_group_disjoint_and_deterministic(tmp_path):
    output = tmp_path / "robust"
    first = build_robust_splits(sample_paths(), output, seed=7)
    second = build_robust_splits(sample_paths(), tmp_path / "robust2", seed=7)
    assert first["strategies"]["composition_disjoint"]["rows"] == second["strategies"]["composition_disjoint"]["rows"]
    for strategy, required_flag in (
        ("composition_disjoint", "composition_disjoint"),
        ("prototype_disjoint", "prototype_disjoint"),
    ):
        paths = {split: output / strategy / f"{split}.csv" for split in ("train", "validation", "test")}
        report = audit_splits(paths, chunksize=100)
        assert report["cross_split"][required_flag] is True
        assert report["cross_split"]["leakage_free_ids"] is True


def test_ood_holdout_preserves_train_and_filters_seen_groups(tmp_path):
    output = tmp_path / "ood"
    report = build_all_ood_holdouts(sample_paths(), output)
    for strategy, flag in (
        ("composition_ood", "composition_disjoint"),
        ("prototype_ood", "prototype_disjoint"),
    ):
        paths = {split: output / strategy / f"{split}.csv" for split in ("train", "validation", "test")}
        audit = audit_splits(paths, chunksize=100)
        assert audit["cross_split"][flag] is True
        assert report["strategies"][strategy]["splits"]["train"]["written_rows"] == 50


def test_ood_evaluation_keeps_frozen_predictions(tmp_path):
    import pandas as pd

    holdout = tmp_path / "holdout.csv"
    pd.DataFrame({"material_id": ["mp-1", "mp-2"]}).to_csv(holdout, index=False)
    predictions = tmp_path / "predictions.csv"
    rows = {"material_id": ["mp-1", "mp-2"]}
    for prop, expected in (
        ("band_gap", [1.0, 2.0]), ("volume", [10.0, 20.0]),
        ("is_gap_direct", [0.0, 1.0]),
    ):
        rows[f"expected_{prop}"] = expected
        rows[f"safe_baseline_{prop}"] = expected
        rows[f"router_{prop}"] = expected
        rows[f"selected_method_{prop}"] = ["safe_baseline", "safe_baseline"]
    pd.DataFrame(rows).to_csv(predictions, index=False)
    report = evaluate_ood_subset(holdout, predictions, tmp_path / "report.json", strategy="smoke")
    assert report["prediction_rows"] == 2
    assert report["router_refit_on_test"] is False


def test_prediction_artifacts_are_subset_by_holdout_id(tmp_path):
    import pandas as pd
    from textedge_router.subset_predictions import VALIDATION_FILES

    source = tmp_path / "source"
    source.mkdir()
    pd.DataFrame({"material_id": ["a", "b"], "prediction_band_gap": [1, 2]}).to_csv(
        source / VALIDATION_FILES[0], index=False
    )
    validation = tmp_path / "validation.csv"
    test = tmp_path / "test.csv"
    pd.DataFrame({"material_id": ["b"]}).to_csv(validation, index=False)
    pd.DataFrame({"material_id": ["c"]}).to_csv(test, index=False)
    output = tmp_path / "output"
    report = subset_prediction_artifacts(source, validation, test, output)
    assert report["validation"][VALIDATION_FILES[0]]["rows"] == 1
    assert pd.read_csv(output / VALIDATION_FILES[0])["material_id"].tolist() == ["b"]


def test_mp_enrichment_keeps_current_snapshot_separate(tmp_path):
    cache = {
        "mp-759684": {
            "material_id": "mp-759684", "formation_energy_per_atom": -1.2,
            "energy_per_atom": -4.3, "energy_above_hull": 0.01,
        }
    }
    report = write_enriched_splits(
        sample_paths(), tmp_path / "enriched", cache, database_version="2099_01_01"
    )
    assert report["database_version"] == "2099_01_01"
    assert "not reconstructed 2022" in report["warning"]


def test_research_lockbox_marks_seen_tests_as_diagnostics_only(tmp_path):
    from textedge_router.protocol import freeze_research_lockbox

    evidence = tmp_path / "result.json"
    evidence.write_text('{"status":"complete"}', encoding="utf-8")
    report = freeze_research_lockbox(tmp_path / "protocol.json", {"result": evidence})
    assert report["development_phase_closed"] is True
    assert report["lockbox_labels_hidden_until_policy_frozen"] is True
    assert "diagnostics_only" in report["allowed_future_use_of_seen_tests"]


def test_external_mp_lockbox_excludes_historical_ids_and_separates_labels(tmp_path):
    import csv
    from textedge_router.mp_external_lockbox import (
        deterministic_sample, eligible_external_records, historical_index, write_lockbox,
    )

    paths = list(sample_paths().values())
    historical = historical_index(paths)
    old_id = next(iter(historical["material_ids"]))
    base = {
        "formula_pretty": "XeKr", "symmetry": {"crystal_system": "cubic", "symbol": "Pm-3m"},
        "nsites": 2, "band_gap": 1.2, "volume": 42.0, "is_gap_direct": True,
        "formation_energy_per_atom": -1.0, "energy_per_atom": -2.0, "energy_above_hull": 0.0,
    }
    eligible = eligible_external_records([
        {**base, "material_id": old_id},
        {**base, "material_id": "mp-new-2"},
        {**base, "material_id": "mp-new-1"},
    ], historical)
    assert {row["material_id"] for row in eligible} == {"mp-new-1", "mp-new-2"}
    selected = deterministic_sample(eligible, 1, "fixed")
    inventory = tmp_path / "inventory.jsonl"
    inventory.write_text("{}\n", encoding="utf-8")
    report = write_lockbox(
        selected, tmp_path / "lockbox", database_version="2099_01_01",
        inventory_path=inventory, historical_paths=paths, requested_size=1,
    )
    with open(report["features"]["path"], encoding="utf-8", newline="") as stream:
        feature_fields = csv.DictReader(stream).fieldnames
    with open(report["sealed_labels"]["path"], encoding="utf-8", newline="") as stream:
        label_fields = csv.DictReader(stream).fieldnames
    assert "band_gap" not in feature_fields
    assert "band_gap" in label_fields
    assert report["selection_uses_target_values"] is False


def test_research_analysis_compares_multiple_scenarios(tmp_path):
    import pandas as pd
    data = tmp_path / "test.csv"
    pd.DataFrame({
        "material_id": ["mp-1", "mp-2"], "formula": ["NaCl", "KBr"],
        "description": [
            "NaCl crystallizes in the cubic Fm-3m space group.",
            "KBr crystallizes in the cubic Fm-3m space group.",
        ],
    }).to_csv(data, index=False)
    pred = tmp_path / "pred.csv"
    rows = {"material_id": ["mp-1", "mp-2"]}
    for prop, expected in (
        ("band_gap", [1.0, 2.0]), ("volume", [10.0, 20.0]),
        ("is_gap_direct", [0.0, 1.0]),
    ):
        rows[f"expected_{prop}"] = expected
        rows[f"safe_baseline_{prop}"] = expected
        rows[f"router_{prop}"] = expected
        rows[f"selected_method_{prop}"] = ["safe_baseline", "safe_baseline"]
    pd.DataFrame(rows).to_csv(pred, index=False)
    report = analyze(
        {"a": (data, pred), "b": (data, pred)}, tmp_path / "summary.json",
        tmp_path / "atlas.csv", minimum_group=1,
    )
    assert set(report["scenarios"]) == {"a", "b"}


def test_validation_fold_is_deterministic_and_nonempty():
    import pandas as pd
    first = calibration_mask(pd.Index([f"mp-{i}" for i in range(100)]))
    second = calibration_mask(pd.Index([f"mp-{i}" for i in range(100)]))
    assert (first == second).all()
    assert first.any() and (~first).any()


def test_qa_parsing_and_rank_fusion_are_deterministic():
    assert property_from_question("What is the is_gap_direct of mp-1?") == "is_gap_direct"
    assert property_from_question("Compare band gap") == "band_gap"
    assert reciprocal_rank_fusion(["a", "b"], ["b", "c"])[0] == "b"
    assert weighted_reciprocal_rank_fusion([["a"], ["b"]], [1.0, 2.0])[0] == "b"


def test_multihop_question_is_classified_before_direct_lookup():
    question = "Between mp-1 and mp-2, select the larger-volume crystal, then give its band_gap."
    assert plan_query(question).intent is Intent.MULTI_HOP


def test_qa_typed_equality_allows_numeric_tolerance_not_type_coercion():
    assert typed_equal({"value": 1.0}, {"value": 1.0 + 1e-10})
    assert not typed_equal({"value": "1.0"}, {"value": 1.0})


def test_hyde_salvages_partial_generation_for_retrieval():
    partial, note = validate_hypothesis_response({
        "done_reason": "length",
        "response": '{"hypothesis":"NaCl is a hypothetical cubic crystal with octahedral',
    })
    assert partial and "NaCl" in partial
    assert note == "salvaged_truncated_json"
    raw, note = validate_hypothesis_response({
        "done_reason": "stop", "response": "NaCl cubic crystal retrieval document"
    })
    assert raw and note == "salvaged_raw_generation"
    assert validate_hypothesis_response({"done_reason": "length", "response": "{}"})[0] is None
    valid, error = validate_hypothesis_response({
        "done_reason": "stop", "response": '{"hypothesis":"NaCl is a hypothetical cubic crystal."}'
    })
    assert valid and error is None


def test_prediction_gate_keeps_frozen_feature_schema_when_hyde_is_disabled():
    import pandas as pd

    validation = pd.DataFrame({
        "prediction_llm_prop": [1.0], "prediction_vector": [1.1],
        "prediction_hybrid": [1.1], "prediction_hyde": [0.9],
        "prediction_graph": [1.2], "prediction_structured": [1.0],
        "prediction_safe_baseline": [1.05], "hyde_neighbor_count": [8],
    })
    test = validation.drop(columns=["hyde_neighbor_count"]).copy()
    schema = list(_feature_frame(validation).columns)
    assert list(_feature_frame(test).reindex(columns=schema).columns) == schema
    assert _feature_frame(test).reindex(columns=schema)["hyde_neighbor_count"].isna().all()


def test_robocrys_backup_window_writes_exact_requested_usable_rows(tmp_path):
    import csv
    import json

    source = tmp_path / "features.csv"
    fields = ["material_id", "formula", "description"]
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for number in range(5):
            writer.writerow({
                "material_id": f"mp-{number}", "formula": f"X{number}",
                "description": "",
            })
    descriptions = {
        "mp-0": {"status": "usable", "description": "zero"},
        "mp-1": {"status": "timed_out", "description": None},
        "mp-2": {"status": "usable", "description": "two"},
        "mp-3": {"status": "usable", "description": "three"},
        "mp-4": {"status": "usable", "description": "four"},
    }
    output = tmp_path / "enriched.csv"
    manifest = tmp_path / "manifest.json"
    report = write_enriched_features(
        source, output, descriptions, manifest,
        minimum_coverage=0.75, limit=5, output_limit=3,
    )
    rows = list(csv.DictReader(output.open(encoding="utf-8", newline="")))
    assert [row["material_id"] for row in rows] == ["mp-0", "mp-2", "mp-3"]
    assert report["output_rows"] == 3
    assert json.loads(manifest.read_text(encoding="utf-8"))["requested_output_rows"] == 3


def test_confirmation_audit_requires_blind_unique_nonoverlapping_rows(tmp_path):
    import pandas as pd

    blind = tmp_path / "blind.csv"
    pd.DataFrame({
        "material_id": ["mp-new-1", "mp-new-2"],
        "band_gap": [None, None], "volume": [None, None],
        "is_gap_direct": [None, None],
    }).to_csv(blind, index=False)
    prior = tmp_path / "prior.csv"
    pd.DataFrame({"material_id": ["mp-old"]}).to_csv(prior, index=False)
    report = audit_confirmation_input(
        blind, [prior], tmp_path / "audit.json", expected_rows=2,
    )
    assert report["rows"] == 2
    assert not any(report["target_nonempty_counts"].values())
    assert not any(report["prior_overlap_counts"].values())
