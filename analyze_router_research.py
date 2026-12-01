"""Offline error atlas, router ablations, Hybrid v1-v2 and HyDE comparison.

Gold answers are used only after prediction for diagnosis.  None of the error
labels or correctness outcomes are exposed to the deployable router.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import benchmark_mof_router as router
import compare_mof_150_fair as fair


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BENCHMARK = ROOT / "data" / "mof_benchmark_1100_v1.json"
OUTPUT = RESULTS / "mof_1100_router_v4_research_diagnostics.json"
ERROR_CSV = RESULTS / "mof_1100_router_v4_graphrag_error_atlas.csv"


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            rows[str(row["id"])] = row
        except (json.JSONDecodeError, KeyError):
            continue
    return rows


def score(case: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
    return fair.score_case(case, row)


def failure_reason(case: Mapping[str, Any], row: Mapping[str, Any], result: Mapping[str, Any]) -> str:
    prediction = row.get("prediction")
    evidence = row.get("evidence", {})
    if row.get("parse_error") is not None or not result.get("schema_valid"):
        return "schema_or_parse_error"
    if not isinstance(prediction, Mapping) or prediction.get("answerable") is False:
        return "abstained_or_unanswerable"
    ref_recall = evidence.get("target_refcode_recall")
    literal = evidence.get("literal_field_coverage")
    if ref_recall is not None and float(ref_recall) < 1.0:
        return "target_entity_not_retrieved"
    if literal is not None and float(literal) < 1.0:
        return "required_evidence_incomplete"
    primary, _ = router.intent_labels(case)
    if primary == "aggregation":
        return "aggregation_or_numeric_reasoning"
    if primary == "comparison":
        return "comparison_reasoning"
    if primary == "cross_property":
        return "cross_property_binding"
    if primary == "multi_hop":
        return "multi_hop_binding"
    return "reader_selected_wrong_fact"


def exact(case: Mapping[str, Any], rows: Mapping[str, Mapping[str, Any]]) -> bool:
    return bool(score(case, rows[str(case["id"])])["exact"])


def graph_incomplete(case: Mapping[str, Any], graph_row: Mapping[str, Any]) -> bool:
    payload = {
        "prediction": graph_row.get("prediction"),
        "parse_error": graph_row.get("parse_error"),
    }
    return router.graph_output_incomplete(payload, case["expected"].keys())


def question_only_aggregation(question: str) -> bool:
    return router.inferred_intent(question) == "aggregation"


def evaluate_ablation(
    cases: list[dict[str, Any]], graph: Mapping[str, Mapping[str, Any]],
    structured: Mapping[str, Mapping[str, Any]], hybrid: Mapping[str, Mapping[str, Any]],
    hyde: Mapping[str, Mapping[str, Any]],
    policy: str,
) -> dict[str, Any]:
    outcomes: list[bool] = []
    choices: Counter[str] = Counter()
    for case in cases:
        case_id = str(case["id"])
        chosen = "graph"
        if policy in {"intent", "completeness", "safe"} and question_only_aggregation(str(case["question"])):
            chosen = "structured"
        elif policy in {"completeness", "safe"} and graph_incomplete(case, graph[case_id]):
            chosen = "structured"
        selected = {"graph": graph, "structured": structured, "hybrid": hybrid, "hyde": hyde}[chosen]
        outcomes.append(exact(case, selected)); choices[chosen] += 1
    return {"count": len(outcomes), "correct": sum(outcomes),
            "accuracy": sum(outcomes) / len(outcomes), "choices": dict(choices)}


def method_summary(cases: list[dict[str, Any]], rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    outcomes = [exact(case, rows) for case in cases]
    return {"count": len(outcomes), "correct": sum(outcomes), "accuracy": sum(outcomes) / len(outcomes)}


def build() -> dict[str, Any]:
    benchmark = fair.load_benchmark(BENCHMARK)
    cases = list(benchmark["cases"])
    graph = load_jsonl(RESULTS / "mof_1100_diversity_v1_1100_graphrag_context_qwen.jsonl")
    structured = load_jsonl(RESULTS / "mof_1100_diversity_v1_1100_structured_context_qwen.jsonl")
    vector = load_jsonl(RESULTS / "mof_1100_router_v1_vector_context_qwen.jsonl")
    hybrid_v1 = load_jsonl(RESULTS / "mof_1100_router_v1_hybrid_context_qwen.jsonl")
    hybrid_v2 = load_jsonl(RESULTS / "mof_1100_router_v2_hybrid_context_qwen.jsonl")
    hyde_v1 = load_jsonl(RESULTS / "mof_1100_router_v3_hyde_context_qwen.jsonl")
    hyde_v2 = load_jsonl(RESULTS / "mof_1100_router_v4_hyde_v2_context_qwen.jsonl")
    required = {
        "graph": graph, "structured": structured, "vector": vector,
        "hybrid_v1": hybrid_v1, "hybrid_v2": hybrid_v2,
        "hyde_v1": hyde_v1, "hyde_v2": hyde_v2,
    }
    for name, rows in required.items():
        if len(rows) != len(cases):
            raise ValueError(f"{name}: {len(rows)}/{len(cases)} sonuç mevcut")

    atlas_rows: list[dict[str, Any]] = []
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        row = graph[str(case["id"])]
        result = score(case, row)
        if result["exact"]:
            continue
        primary, flags = router.intent_labels(case)
        reason = failure_reason(case, row, result)
        rescued = {
            "vector": exact(case, vector), "hybrid_v2": exact(case, hybrid_v2),
            "hyde_v1": exact(case, hyde_v1), "hyde_v2": exact(case, hyde_v2),
            "structured": exact(case, structured),
        }
        record = {
            "id": case["id"], "primary_intent": primary,
            "intent_flags": "|".join(flags), "failure_reason": reason,
            "question": case["question"], "expected": json.dumps(case["expected"], ensure_ascii=False),
            "prediction": json.dumps(row.get("prediction"), ensure_ascii=False),
            **{f"rescued_by_{name}": value for name, value in rescued.items()},
        }
        atlas_rows.append(record)
        if len(examples[reason]) < 3:
            examples[reason].append({key: record[key] for key in ("id", "primary_intent", "question", "expected", "prediction")})

    by_intent: dict[str, Any] = {}
    for intent in sorted({row["primary_intent"] for row in atlas_rows}):
        selected = [row for row in atlas_rows if row["primary_intent"] == intent]
        by_intent[intent] = {
            "failures": len(selected),
            "failure_reasons": dict(Counter(row["failure_reason"] for row in selected)),
            "rescued_by_vector": sum(row["rescued_by_vector"] for row in selected),
            "rescued_by_hybrid_v2": sum(row["rescued_by_hybrid_v2"] for row in selected),
            "rescued_by_hyde_v1": sum(row["rescued_by_hyde_v1"] for row in selected),
            "rescued_by_hyde_v2": sum(row["rescued_by_hyde_v2"] for row in selected),
            "rescued_by_structured": sum(row["rescued_by_structured"] for row in selected),
            "rescued_by_any": sum(any((row["rescued_by_vector"], row["rescued_by_hybrid_v2"], row["rescued_by_hyde_v1"], row["rescued_by_hyde_v2"], row["rescued_by_structured"])) for row in selected),
        }

    splits = {name: [case for case in cases if router.deterministic_split(case) == name] for name in ("train", "validation", "test")}
    ablations: dict[str, Any] = {}
    for split, selected in {"overall": cases, **splits}.items():
        graph_summary = method_summary(selected, graph)
        oracle = [any(exact(case, rows) for rows in (vector, hybrid_v2, hyde_v2, graph, structured)) for case in selected]
        ablations[split] = {
            "graph_only": graph_summary,
            "intent_aggregation_router": evaluate_ablation(selected, graph, structured, hybrid_v2, hyde_v2, "intent"),
            "graph_completeness_fallback": evaluate_ablation(selected, graph, structured, hybrid_v2, hyde_v2, "completeness"),
            "safe_graph_first_router": evaluate_ablation(selected, graph, structured, hybrid_v2, hyde_v2, "safe"),
            "oracle_upper_bound": {"count": len(oracle), "correct": sum(oracle), "accuracy": sum(oracle) / len(oracle)},
        }

    v2_comparison: dict[str, Any] = {"status": "running", "completed": len(hybrid_v2), "total": len(cases)}
    if len(hybrid_v2) == len(cases):
        v1_outcomes = {str(case["id"]): exact(case, hybrid_v1) for case in cases}
        v2_outcomes = {str(case["id"]): exact(case, hybrid_v2) for case in cases}
        v2_comparison = {
            "status": "completed", "completed": len(cases), "total": len(cases),
            "hybrid_v1": method_summary(cases, hybrid_v1),
            "hybrid_v2": method_summary(cases, hybrid_v2),
            "improved_questions": sum(not v1_outcomes[key] and v2_outcomes[key] for key in v1_outcomes),
            "regressed_questions": sum(v1_outcomes[key] and not v2_outcomes[key] for key in v1_outcomes),
            "by_intent": {},
        }
        for intent in sorted({router.intent_labels(case)[0] for case in cases}):
            selected = [case for case in cases if router.intent_labels(case)[0] == intent]
            v2_comparison["by_intent"][intent] = {
                "hybrid_v1": method_summary(selected, hybrid_v1),
                "hybrid_v2": method_summary(selected, hybrid_v2),
            }

    payload = {
        "schema_version": "1.0", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "methodology_note": "Gold correctness is used post-hoc for diagnosis only; router inputs contain no gold values or error labels.",
        "graphrag_error_atlas": {
            "total_failures": len(atlas_rows),
            "failure_reasons": dict(Counter(row["failure_reason"] for row in atlas_rows)),
            "by_intent": by_intent, "examples": dict(examples),
        },
        "router_ablations": ablations,
        "v1_v2_comparison": v2_comparison,
        "hyde_v1": {
            "status": "completed", "method": "hypothetical_document_embeddings",
            "hypothetical_text_used_for_retrieval_only": True,
            "overall": method_summary(cases, hyde_v1),
            "by_intent": {
                intent: method_summary(
                    [case for case in cases if router.intent_labels(case)[0] == intent], hyde_v1
                )
                for intent in sorted({router.intent_labels(case)[0] for case in cases})
            },
        },
        "hyde_v2": {
            "status": "completed", "method": "identifier_preserving_hyde_v2",
            "hypothetical_text_used_for_retrieval_only": True,
            "overall": method_summary(cases, hyde_v2),
            "unique_correct_vs_v1": sum(
                exact(case, hyde_v2) and not exact(case, hyde_v1) for case in cases
            ),
            "regressed_vs_v1": sum(
                exact(case, hyde_v1) and not exact(case, hyde_v2) for case in cases
            ),
            "by_intent": {
                intent: method_summary(
                    [case for case in cases if router.intent_labels(case)[0] == intent], hyde_v2
                )
                for intent in sorted({router.intent_labels(case)[0] for case in cases})
            },
        },
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with ERROR_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(atlas_rows[0])); writer.writeheader(); writer.writerows(atlas_rows)
    print(json.dumps({"output": str(OUTPUT), "error_csv": str(ERROR_CSV),
                      "graph_failures": len(atlas_rows), "v2": v2_comparison["status"],
                      "test_ablations": ablations["test"]}, ensure_ascii=False, indent=2))
    return payload


if __name__ == "__main__":
    build()
