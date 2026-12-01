"""Create immutable, one-row-per-question v5 checkpoint snapshots."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import compare_mof_150_fair as fair
import router_policy_v5 as policy


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "canonical_v5"
BENCHMARK = ROOT / "data" / "mof_benchmark_1100_v1.json"
SOURCES = {
    policy.SYSTEM_VECTOR: RESULTS / "mof_1100_router_v1_vector_context_qwen.jsonl",
    policy.SYSTEM_HYBRID: RESULTS / "mof_1100_router_v2_hybrid_context_qwen.jsonl",
    policy.SYSTEM_HYDE: RESULTS / "mof_1100_router_v4_hyde_v2_context_qwen.jsonl",
    policy.SYSTEM_GRAPH: RESULTS / "mof_1100_diversity_v1_1100_graphrag_context_qwen.jsonl",
    policy.SYSTEM_STRUCTURED: RESULTS / "mof_1100_diversity_v1_1100_structured_context_qwen.jsonl",
}


def build() -> dict[str, Any]:
    policy.verify_frozen_manifest(ROOT)
    benchmark = fair.load_benchmark(BENCHMARK)
    ordered_ids = [str(case["id"]) for case in benchmark["cases"]]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    audits: list[dict[str, Any]] = []
    outputs: dict[str, str] = {}
    for method, source in SOURCES.items():
        index, audit = policy.load_checkpoint_index(
            source,
            system=method,
            expected_ids=ordered_ids,
            canonicalization="last",
        )
        target = OUTPUT / f"{method}.jsonl"
        temporary = target.with_suffix(".jsonl.building")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for case_id in ordered_ids:
                handle.write(json.dumps(index[case_id], ensure_ascii=False, separators=(",", ":")) + "\n")
        temporary.replace(target)
        policy.load_checkpoint_index(
            target,
            system=method,
            expected_ids=ordered_ids,
            canonicalization="reject",
        )
        item = audit.to_dict()
        item.update(
            {
                "source_sha256": policy.sha256_file(source),
                "canonical_path": str(target),
                "canonical_sha256": policy.sha256_file(target),
            }
        )
        audits.append(item)
        outputs[method] = str(target)
    manifest = {
        "schema_version": "5.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_sha256": policy.sha256_file(BENCHMARK),
        "question_count": len(ordered_ids),
        "legacy_rule": "last occurrence reproduces router_v4 analysis",
        "future_rule": "duplicates rejected",
        "outputs": outputs,
        "audits": audits,
    }
    manifest_path = OUTPUT / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
