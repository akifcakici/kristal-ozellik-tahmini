"""Build an audited five-method router analysis from completed checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import compare_mof_150_fair as fair
import router_policy_v5 as policy


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BENCHMARK = ROOT / "data" / "mof_benchmark_1100_v1.json"
OUTPUT_JSON = RESULTS / "mof_1100_router_v5_analysis.json"
OUTPUT_CSV = RESULTS / "mof_1100_router_v5_all_methods.csv"
CHECKPOINTS = {
    policy.SYSTEM_VECTOR: RESULTS / "mof_1100_router_v1_vector_context_qwen.jsonl",
    policy.SYSTEM_HYBRID: RESULTS / "mof_1100_router_v2_hybrid_context_qwen.jsonl",
    policy.SYSTEM_HYDE: RESULTS / "mof_1100_router_v4_hyde_v2_context_qwen.jsonl",
    policy.SYSTEM_GRAPH: RESULTS / "mof_1100_diversity_v1_1100_graphrag_context_qwen.jsonl",
    policy.SYSTEM_STRUCTURED: RESULTS / "mof_1100_diversity_v1_1100_structured_context_qwen.jsonl",
}


def route_case(case: Mapping[str, Any]) -> policy.RouteCase:
    required = tuple(case.get("scoring", {}).get("required_fields") or case["expected"].keys())
    return policy.RouteCase(
        question=str(case["question"]),
        required_fields=required,
        scoring=dict(case["scoring"]),
    )


def aggregate(values: Iterable[bool]) -> dict[str, Any]:
    outcomes = list(values)
    correct = sum(outcomes)
    return {
        "count": len(outcomes),
        "correct": correct,
        "accuracy": correct / len(outcomes) if outcomes else None,
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    systems = {
        method: aggregate(row["methods"][method]["exact"] for row in rows)
        for method in policy.METHODS
    }
    baseline = aggregate(row["baseline_exact"] for row in rows)
    router = aggregate(row["router_exact"] for row in rows)
    oracle = aggregate(row["oracle_exact"] for row in rows)
    return {
        "systems": systems,
        "baseline_v4_policy": baseline,
        "router_v5": router,
        "oracle": oracle,
        "router_choices": {
            method: sum(row["router_method"] == method for row in rows)
            for method in policy.METHODS
        },
        "non_regression": router["correct"] >= baseline["correct"],
        "exactly_preserved_baseline": router["correct"] == baseline["correct"],
    }


def build(*, write_outputs: bool = True) -> dict[str, Any]:
    manifest = policy.verify_frozen_manifest(ROOT)
    benchmark = fair.load_benchmark(BENCHMARK)
    cases = list(benchmark["cases"])
    expected_ids = [str(case["id"]) for case in cases]

    raw_by_method: dict[str, dict[str, dict[str, Any]]] = {}
    audits: list[dict[str, Any]] = []
    for method, path in CHECKPOINTS.items():
        index, audit = policy.load_checkpoint_index(
            path,
            system=method,
            expected_ids=expected_ids,
            canonicalization="last",
        )
        raw_by_method[method] = index
        audits.append(audit.to_dict())

    rows: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case["id"])
        raw_methods = {method: raw_by_method[method][case_id] for method in policy.METHODS}
        deployable_case = route_case(case)
        decision = policy.choose_method(deployable_case, raw_methods)
        baseline_method, baseline_reason = policy.baseline_choice(deployable_case, raw_methods)
        scored_methods = {
            method: fair.score_case(case, raw_methods[method])
            for method in policy.METHODS
        }
        baseline_exact = bool(scored_methods[baseline_method]["exact"])
        router_exact = bool(scored_methods[decision.method]["exact"])
        if router_exact != baseline_exact:
            raise AssertionError(
                f"Non-regression equivalence invariant failed for {case_id}: "
                f"{baseline_method} -> {decision.method}"
            )
        rows.append(
            {
                "id": case_id,
                "question": case["question"],
                "category": case["category"],
                "subcategory": case["subcategory"],
                "split": __import__("benchmark_mof_router").deterministic_split(case),
                "required_fields": list(deployable_case.required_fields),
                "methods": scored_methods,
                "baseline_method": baseline_method,
                "baseline_reason": baseline_reason,
                "baseline_exact": baseline_exact,
                "router_method": decision.method,
                "router_reason": decision.reason,
                "router_intent": decision.intent,
                "router_exact": router_exact,
                "equivalent_to_baseline": decision.equivalent_to_baseline,
                "examined_candidates": list(decision.examined_candidates),
                "oracle_exact": any(scored_methods[method]["exact"] for method in policy.METHODS),
            }
        )

    overall = summarize(rows)
    by_split = {
        split: summarize([row for row in rows if row["split"] == split])
        for split in ("train", "validation", "test")
    }
    if not overall["exactly_preserved_baseline"] or not by_split["test"]["exactly_preserved_baseline"]:
        raise AssertionError("Router v5 failed the frozen non-regression gate")

    payload = {
        "schema_version": "5.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": str(BENCHMARK),
        "question_count": len(rows),
        "method_labels": policy.SHORT,
        "methodology": {
            "deployable_inputs": [
                "question_text",
                "required_output_field_names",
                "method_predictions",
                "parse_status",
            ],
            "forbidden_router_inputs": [
                "expected_values",
                "method_correctness",
                "target_refcode_recall",
                "target_doi_recall",
                "literal_field_coverage",
                "field_literal_hits",
            ],
            "gold_used_only_after_routing_for_evaluation": True,
            "baseline_policy": "router_v4_graph_first",
            "alternative_activation": "complete canonical agreement with baseline required fields",
            "disagreement_rescue_rules": "disabled_until_validation_gain_is_proven",
            "legacy_checkpoint_canonicalization": manifest["deduplication_policy"],
        },
        "checkpoint_audits": audits,
        "overall": overall,
        "by_split": by_split,
        "by_intent": {
            intent: summarize([row for row in rows if row["router_intent"] == intent])
            for intent in sorted({row["router_intent"] for row in rows})
        },
        "rows": rows,
    }

    if write_outputs:
        OUTPUT_JSON.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
            fields = [
                "id",
                "question",
                "category",
                "subcategory",
                "split",
                "required_fields",
                "baseline_method",
                "baseline_reason",
                "baseline_exact",
                "router_method",
                "router_reason",
                "router_intent",
                "router_exact",
                "equivalent_to_baseline",
                "examined_candidates",
                "oracle_exact",
            ]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                flat = {field: row[field] for field in fields}
                flat["required_fields"] = "|".join(row["required_fields"])
                flat["examined_candidates"] = "|".join(row["examined_candidates"])
                writer.writerow(flat)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    payload = build(write_outputs=not args.check_only)
    print(
        json.dumps(
            {
                "overall": payload["overall"],
                "test": payload["by_split"]["test"],
                "checkpoint_audits": payload["checkpoint_audits"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
