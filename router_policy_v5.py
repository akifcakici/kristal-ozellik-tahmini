"""Leakage-safe five-method routing policy for the MOF benchmark.

The v4 deployable policy selected only GraphRAG or Structured.  This module
keeps that policy as a non-regression baseline and permits Vector, Hybrid, and
HyDE to become the selected method only when their required answer fields are
canonically equivalent to the baseline output.  Gold values and correctness
labels are never inputs to :func:`choose_method`.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import compare_mof_150_fair as fair


SYSTEM_VECTOR = "vector_context_qwen"
SYSTEM_HYBRID = "hybrid_context_qwen"
SYSTEM_HYDE = "hyde_v2_context_qwen"
SYSTEM_GRAPH = fair.SYSTEM_GRAPHRAG
SYSTEM_STRUCTURED = fair.SYSTEM_STRUCTURED
METHODS = (
    SYSTEM_VECTOR,
    SYSTEM_HYBRID,
    SYSTEM_HYDE,
    SYSTEM_GRAPH,
    SYSTEM_STRUCTURED,
)
SHORT = {
    SYSTEM_VECTOR: "Vector",
    SYSTEM_HYBRID: "Hybrid",
    SYSTEM_HYDE: "HyDE",
    SYSTEM_GRAPH: "GraphRAG",
    SYSTEM_STRUCTURED: "Structured",
}


@dataclass(frozen=True)
class RouteCase:
    """Deployable case metadata.  It deliberately has no expected values."""

    question: str
    required_fields: tuple[str, ...]
    scoring: Mapping[str, Any]


@dataclass(frozen=True)
class RouteDecision:
    method: str
    reason: str
    baseline_method: str
    baseline_reason: str
    intent: str
    equivalent_to_baseline: bool
    examined_candidates: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointAudit:
    path: str
    system: str
    physical_rows: int
    unique_ids: int
    duplicate_ids: int
    conflicting_duplicate_ids: int
    canonicalization: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def verify_frozen_manifest(root: Path, manifest_path: Path | None = None) -> dict[str, Any]:
    path = manifest_path or root / "baseline_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    mismatches: list[str] = []
    for relative, expected_hash in manifest["files"].items():
        candidate = root / relative
        if not candidate.exists():
            mismatches.append(f"missing:{relative}")
            continue
        actual = sha256_file(candidate)
        if actual != str(expected_hash).upper():
            mismatches.append(f"hash:{relative}:{actual}")
    if mismatches:
        raise ValueError("Frozen baseline integrity failure: " + "; ".join(mismatches))
    return manifest


def _scientific_signature(row: Mapping[str, Any]) -> str:
    payload = {
        "prediction": row.get("prediction"),
        "parse_error": row.get("parse_error"),
        "evidence_sha256": row.get("evidence", {}).get("sha256"),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_checkpoint_index(
    path: Path,
    *,
    system: str,
    expected_ids: Iterable[str] | None = None,
    canonicalization: str = "last",
) -> tuple[dict[str, dict[str, Any]], CheckpointAudit]:
    """Load a checkpoint with an explicit, audited duplicate policy.

    Legacy v4 analysis silently used the last physical row for an ID.  We keep
    that rule only to reproduce v4.  Newly generated v5 checkpoints must use
    ``canonicalization='reject'`` so duplicate work cannot be hidden.
    """

    if canonicalization not in {"last", "first", "reject"}:
        raise ValueError(f"Unknown canonicalization: {canonicalization}")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    physical_rows = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        physical_rows += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
        row_id = str(row.get("id", ""))
        if not row_id:
            raise ValueError(f"Missing id at {path}:{line_number}")
        if str(row.get("system")) != system:
            raise ValueError(
                f"System mismatch at {path}:{line_number}: {row.get('system')!r} != {system!r}"
            )
        grouped[row_id].append(row)

    duplicate_groups = {row_id: rows for row_id, rows in grouped.items() if len(rows) > 1}
    conflicting = sum(
        len({_scientific_signature(row) for row in rows}) > 1
        for rows in duplicate_groups.values()
    )
    if canonicalization == "reject" and duplicate_groups:
        raise ValueError(f"Duplicate checkpoint IDs are forbidden in v5: {path}")

    selector = 0 if canonicalization == "first" else -1
    index = {row_id: rows[selector] for row_id, rows in grouped.items()}
    if expected_ids is not None:
        expected = {str(value) for value in expected_ids}
        missing = sorted(expected - set(index))
        extra = sorted(set(index) - expected)
        if missing or extra:
            raise ValueError(
                f"Checkpoint ID mismatch for {path}: missing={missing[:8]}, extra={extra[:8]}"
            )
    audit = CheckpointAudit(
        path=str(path),
        system=system,
        physical_rows=physical_rows,
        unique_ids=len(index),
        duplicate_ids=len(duplicate_groups),
        conflicting_duplicate_ids=conflicting,
        canonicalization=canonicalization,
    )
    return index, audit


def inferred_intent(question: str) -> str:
    """Infer intent only from the user-visible question."""

    text = fair.normalized_text(question)
    if any(
        cue in text
        for cue in (
            "ortalama",
            "en yuksek",
            "en dusuk",
            "maksimum",
            "minimum",
            "korelasyon",
            "kac ",
            "sayisi",
            "yuzde",
            "dagilim",
            "aralik",
            "kapsam",
        )
    ):
        return "aggregation"
    if any(cue in text for cue in ("yayin", "literatur", "sentez", "uygulama")):
        return "semantic"
    if any(cue in text for cue in ("karsilastir", "hangisi", "ustunde", "altinda")):
        return "comparison"
    if any(cue in text for cue in ("takma ad", "adindan", "giderek", "uzerinden")):
        return "multi_hop"
    return "direct_lookup"


def output_complete(row: Mapping[str, Any], required_fields: Sequence[str]) -> bool:
    prediction = row.get("prediction")
    if row.get("parse_error") is not None or not isinstance(prediction, Mapping):
        return False
    if prediction.get("answerable") is False:
        return False
    return all(field in prediction and prediction.get(field) is not None for field in required_fields)


def baseline_choice(
    route_case: RouteCase,
    method_rows: Mapping[str, Mapping[str, Any]],
) -> tuple[str, str]:
    """Reproduce the v4 Graph-first policy without gold values."""

    intent = inferred_intent(route_case.question)
    if intent == "aggregation":
        return SYSTEM_STRUCTURED, "aggregation_to_structured"
    if not output_complete(method_rows[SYSTEM_GRAPH], route_case.required_fields):
        return SYSTEM_STRUCTURED, "incomplete_graph_to_structured"
    return SYSTEM_GRAPH, "graph_default"


def predictions_equivalent(
    route_case: RouteCase,
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> bool:
    """Compare two predictions without consulting a gold answer."""

    left_prediction = left.get("prediction")
    right_prediction = right.get("prediction")
    if not isinstance(left_prediction, Mapping) or not isinstance(right_prediction, Mapping):
        return False
    for field in route_case.required_fields:
        left_value = left_prediction.get(field)
        right_value = right_prediction.get(field)
        if not fair.compare_value(
            left_value,
            right_value,
            field=field,
            scoring=route_case.scoring,
        ):
            return False
        if not fair.compare_value(
            right_value,
            left_value,
            field=field,
            scoring=route_case.scoring,
        ):
            return False
    return True


def candidate_order(intent: str) -> tuple[str, ...]:
    """Intent-specialized RAG candidates; all are guarded by equivalence."""

    if intent == "semantic":
        return SYSTEM_HYBRID, SYSTEM_HYDE, SYSTEM_VECTOR
    if intent in {"comparison", "multi_hop"}:
        return SYSTEM_HYDE, SYSTEM_HYBRID, SYSTEM_VECTOR
    if intent == "direct_lookup":
        return SYSTEM_HYDE, SYSTEM_HYBRID, SYSTEM_VECTOR
    return ()


def choose_method(
    route_case: RouteCase,
    method_rows: Mapping[str, Mapping[str, Any]],
) -> RouteDecision:
    """Choose among five methods with a hard non-regression guard.

    The guard permits an alternative RAG only when its required fields are
    complete and canonically equal to the v4 baseline.  Therefore changing the
    selected method cannot change canonical exact accuracy.
    """

    missing_methods = set(METHODS) - set(method_rows)
    if missing_methods:
        raise ValueError(f"Missing method outputs: {sorted(missing_methods)}")
    intent = inferred_intent(route_case.question)
    baseline_method, baseline_reason = baseline_choice(route_case, method_rows)
    baseline_row = method_rows[baseline_method]
    examined: list[str] = []
    for candidate in candidate_order(intent):
        examined.append(candidate)
        candidate_row = method_rows[candidate]
        if not output_complete(candidate_row, route_case.required_fields):
            continue
        if predictions_equivalent(route_case, baseline_row, candidate_row):
            return RouteDecision(
                method=candidate,
                reason=f"{intent}_independent_corroboration",
                baseline_method=baseline_method,
                baseline_reason=baseline_reason,
                intent=intent,
                equivalent_to_baseline=True,
                examined_candidates=tuple(examined),
            )
    return RouteDecision(
        method=baseline_method,
        reason=f"baseline_guard:{baseline_reason}",
        baseline_method=baseline_method,
        baseline_reason=baseline_reason,
        intent=intent,
        equivalent_to_baseline=True,
        examined_candidates=tuple(examined),
    )


def choice_counts(decisions: Iterable[RouteDecision]) -> dict[str, int]:
    counts = Counter(decision.method for decision in decisions)
    return {method: counts.get(method, 0) for method in METHODS}
