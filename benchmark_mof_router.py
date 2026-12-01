"""Run Vector/Hybrid MOF baselines and build a leakage-aware method router.

This module complements ``compare_mof_150_fair.py``.  It never relabels the
existing GraphRAG result as Hybrid RAG: Vector and Hybrid evidence are retrieved
independently, then passed to the same Qwen reader and canonical evaluator.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

import compare_mof_150_fair as fair
from expanded_embeddings import embed_batch


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BENCHMARK = ROOT / "data" / "mof_benchmark_1100_v1.json"
RUN_NAME = "router_v1"
SYSTEM_VECTOR = "vector_context_qwen"
SYSTEM_HYBRID = "hybrid_context_qwen"
SYSTEM_HYDE = "hyde_v2_context_qwen"
SYSTEM_GRAPH = fair.SYSTEM_GRAPHRAG
SYSTEM_STRUCTURED = fair.SYSTEM_STRUCTURED
METHODS = (SYSTEM_VECTOR, SYSTEM_HYBRID, SYSTEM_HYDE, SYSTEM_GRAPH, SYSTEM_STRUCTURED)
SHORT = {
    SYSTEM_VECTOR: "Vector",
    SYSTEM_HYBRID: "Hybrid",
    SYSTEM_HYDE: "HyDE",
    SYSTEM_GRAPH: "GraphRAG",
    SYSTEM_STRUCTURED: "Structured",
}


def tokens(text: Any) -> list[str]:
    return re.findall(r"[a-z0-9]+", fair.normalized_text(text))


def intent_labels(case: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Return an analysis label plus non-exclusive, auditable intent flags."""
    sub = str(case["subcategory"])
    category = str(case["category"])
    flags: set[str] = set()
    if any(key in sub for key in ("comparison", "threshold_decision")):
        flags.add("comparison")
    if any(key in sub for key in (
        "aggregate", "group_numeric", "numeric_range", "filtered_extreme",
        "count", "distribution", "top_", "correlation", "coverage",
        "highest_mean", "percentage",
    )):
        flags.add("aggregation")
    if any(key in sub for key in (
        "cross_profile", "property_join", "two_properties", "clue_to_other_property",
        "clue_to_property", "application_clue", "sphere_co2",
    )):
        flags.add("cross_property")
    if category == "multi_hop_relational" or any(
        key in sub for key in ("alias_profile_publication", "alias_water", "alias_synthesis")
    ):
        flags.add("multi_hop")
    if category == "semantic_unstructured" or any(
        key in sub for key in ("literature", "application", "synthesis", "water_evidence")
    ):
        flags.add("semantic")
    if not flags:
        flags.add("direct_lookup")
    priority = (
        "cross_property", "comparison", "aggregation", "multi_hop", "semantic", "direct_lookup"
    )
    primary = next(label for label in priority if label in flags)
    return primary, sorted(flags)


class DenseSparseRetriever:
    """Dense entity retrieval and BM25+dense reciprocal-rank fusion."""

    def __init__(self) -> None:
        import lancedb

        from real_mof_vectors import database_path
        self.db = lancedb.connect(database_path(fair.EXPANDED_GRAPH_ROOT / "output"))
        self.dense = self.db.open_table("entity_description")
        self.rich = self.db.open_table("rich_evidence")
        entities = pd.read_parquet(
            fair.EXPANDED_GRAPH_ROOT / "output" / "entities.parquet",
            columns=["id", "title", "type", "description"],
        )
        self.rows = entities.to_dict("records")
        self.by_id = {str(row["id"]): row for row in self.rows}
        self.doc_lengths = np.zeros(len(self.rows), dtype=np.int32)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, row in enumerate(self.rows):
            counts = Counter(tokens(f"{row['title']} {row['description']}"))
            self.doc_lengths[index] = sum(counts.values())
            for term, frequency in counts.items():
                self.postings[term].append((index, frequency))
        self.avg_length = float(self.doc_lengths.mean())

    def _embed(self, question: str) -> list[float]:
        import requests

        manifest_path = fair.EXPANDED_GRAPH_ROOT / "output" / "embedding_manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")).get("model") == "minilm_l6_chunked384":
            from real_mof_vectors import encode
            return encode([question])[0]

        return embed_batch(
            requests.Session(), "http://localhost:11434/api/embed",
            "embeddinggemma", [question], 180,
        )[0]

    def _dense_rows(self, vector: Sequence[float], limit: int = 40) -> list[dict[str, Any]]:
        hits = self.dense.search(vector).limit(limit).to_list()
        return [self.by_id[str(hit["id"])] for hit in hits if str(hit["id"]) in self.by_id]

    def _rich_rows(self, vector: Sequence[float], limit: int = 12) -> list[dict[str, Any]]:
        return self.rich.search(vector).limit(limit).to_list()

    def _semantic_rich_rows(
        self, question: str, question_vector: Sequence[float], hypothetical_vector: Sequence[float],
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Fuse and lexically rerank rich passages, deduplicated by MOF source."""
        candidates: dict[str, dict[str, Any]] = {}
        scores: dict[str, float] = defaultdict(float)
        for weight, rows in (
            (1.5, self._rich_rows(question_vector, 12)),
            (0.25, self._rich_rows(hypothetical_vector, 12)),
        ):
            for rank, row in enumerate(rows, start=1):
                source = str(row.get("source", ""))
                key = source or hashlib.sha256(str(row.get("text", "")).encode()).hexdigest()
                candidates.setdefault(key, row)
                scores[key] += weight / (60.0 + rank)
        query_terms = set(tokens(question))
        numbers = set(re.findall(r"\d+(?:[.,]\d+)?", question))
        normalized_question = fair.normalized_text(question)
        anchors: list[str] = []
        for cues, values in (
            (("su", "suda", "kararl"), ("water stability", "stable")),
            (("tga", "termal", "isil"), ("thermal stability", "tga")),
            (("h2", "hidrojen"), ("hydrogen storage", "h2 uptake", "bet surface area")),
            (("ch4", "metan"), ("methane storage", "methane uptake")),
            (("co2", "karbon"), ("co2 uptake", "carbon capture")),
        ):
            if any(cue in normalized_question for cue in cues):
                anchors.extend(values)
        for key, row in candidates.items():
            text = str(row.get("text", ""))
            normalized_row = fair.normalized_text(text)
            text_terms = set(tokens(text))
            scores[key] += 0.05 * len(query_terms & text_terms)
            scores[key] += 0.5 * sum(number.replace(",", ".") in text.replace(",", ".") for number in numbers)
            scores[key] += 0.4 * sum(anchor in normalized_row for anchor in anchors)
        ordered = sorted(candidates, key=lambda key: scores[key], reverse=True)
        return [self._compress_rich_row(question, candidates[key], anchors) for key in ordered[:limit]]

    @staticmethod
    def _compress_rich_row(
        question: str, row: Mapping[str, Any], anchors: Sequence[str], limit: int = 4500,
    ) -> dict[str, Any]:
        """Keep identity and question-relevant evidence; remove profile noise."""
        text = str(row.get("text", ""))
        pieces = re.split(r"(?<=[.!?])\s+|(?=\[[A-D] )", text)
        query_terms = set(tokens(question))
        numbers = set(re.findall(r"\d+(?:[.,]\d+)?", question))
        ranked: list[tuple[float, int, str]] = []
        for index, piece in enumerate(pieces):
            normalized_piece = fair.normalized_text(piece)
            score = 0.02 * len(query_terms & set(tokens(piece)))
            score += 0.4 * sum(anchor in normalized_piece for anchor in anchors)
            score += 0.5 * sum(number.replace(",", ".") in piece.replace(",", ".") for number in numbers)
            if index == 0 or "canonical csd mof" in normalized_piece or "published names" in normalized_piece:
                score += 2.0
            ranked.append((score, -index, piece.strip()))
        selected = sorted(ranked, reverse=True)[:14]
        selected.sort(key=lambda item: -item[1])
        compressed = " ".join(piece for score, _, piece in selected if score > 0)[:limit]
        return {**dict(row), "text": compressed}

    def _bm25(self, question: str, limit: int = 40) -> list[dict[str, Any]]:
        query_terms = set(tokens(question))
        scores: dict[int, float] = defaultdict(float)
        n_docs = len(self.rows)
        k1, b = 1.5, 0.75
        for term in query_terms:
            posting = self.postings.get(term, [])
            if not posting:
                continue
            idf = math.log(1.0 + (n_docs - len(posting) + 0.5) / (len(posting) + 0.5))
            for index, frequency in posting:
                norm = frequency + k1 * (1.0 - b + b * self.doc_lengths[index] / self.avg_length)
                scores[index] += idf * frequency * (k1 + 1.0) / norm
        ranked = sorted(scores, key=scores.get, reverse=True)[:limit]
        return [self.rows[index] for index in ranked]

    @staticmethod
    def _query_identifiers(question: str) -> list[str]:
        """Keep literal MOF/CSD/DOI clues from being diluted by HyDE generation."""
        values: list[str] = []
        values.extend(re.findall(r"\b[A-Z]{6}\b", question))
        values.extend(re.findall(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", question, re.I))
        values.extend(re.findall(r"['\"]([^'\"]{2,80})['\"]", question))
        values.extend(re.findall(
            r"\b(?:MOF|ZIF|DUT|PCN|MIL|UiO|HKUST|NU|SIFSIX|MROF)[-\s]?[A-Za-z0-9()_-]+",
            question, re.I,
        ))
        deduplicated: list[str] = []
        seen: set[str] = set()
        for value in values:
            cleaned = value.strip().rstrip(".,;:?")
            key = fair.normalized_text(cleaned)
            if cleaned and key not in seen:
                seen.add(key)
                deduplicated.append(cleaned)
        return deduplicated

    @staticmethod
    def _render(entity_rows: Sequence[Mapping[str, Any]], rich_rows: Sequence[Mapping[str, Any]], label: str) -> str:
        lines = [label]
        for row in entity_rows:
            lines.append(f"[ENTITY] {row['title']} | {row['type']} | {row['description']}")
        for row in rich_rows:
            lines.append(f"[TEXT] {row['source']} | {row['text']}")
        return "\n".join(lines)[:16000]

    def vector(self, question: str) -> tuple[str, dict[str, Any]]:
        vector = self._embed(question)
        dense = self._dense_rows(vector, 16)
        rich = self._rich_rows(vector, 8)
        context = self._render(dense, rich, "VECTOR RAG DENSE RETRIEVAL EVIDENCE")
        return context, {
            "method": "dense_embedding_retrieval",
            "dense_entity_count": len(dense), "dense_text_count": len(rich),
            "graph_traversal": False, "answer_keys_used": False,
        }

    def hybrid(self, question: str) -> tuple[str, dict[str, Any]]:
        vector = self._embed(question)
        dense = self._dense_rows(vector, 50)
        sparse = self._bm25(question, 50)
        ranks: dict[str, float] = defaultdict(float)
        candidates: dict[str, dict[str, Any]] = {}
        for result in (dense, sparse):
            for rank, row in enumerate(result, start=1):
                row_id = str(row["id"])
                ranks[row_id] += 1.0 / (60.0 + rank)
                candidates[row_id] = row
        # RRF alone can rank a semantically common but wrong MOF above an exact
        # CSD/alias hit.  Hybrid v2 applies a query-focused lexical rerank and
        # deliberately keeps the reader context short.
        normalized_question = fair.normalized_text(question)
        csd_codes = {
            value.upper() for value in re.findall(r"\b[A-Z]{6}\b", question)
        }
        quoted = [fair.normalized_text(value) for value in re.findall(r"'([^']+)'", question)]
        identifiers: list[str] = [fair.normalized_text(value) for value in csd_codes]
        for value in quoted:
            if any(
                marker in normalized_question
                for marker in (f"'{value}' adli mof", f"'{value}' takma ad", f"'{value}' adindan")
            ):
                identifiers.append(value)

        def focus_score(row_id: str) -> tuple[float, float]:
            row = candidates[row_id]
            title = fair.normalized_text(row["title"])
            description = fair.normalized_text(row["description"])
            exact = sum(
                identifier in title or identifier in description
                for identifier in identifiers if identifier
            )
            query_terms = set(tokens(question))
            row_terms = set(tokens(f"{row['title']} {row['description']}"))
            overlap = len(query_terms & row_terms) / max(1, len(query_terms))
            return exact * 10.0 + overlap, ranks[row_id]

        ordered_ids = sorted(candidates, key=focus_score, reverse=True)
        limit = 6 if identifiers else 10
        fused = [candidates[row_id] for row_id in ordered_ids[:limit]]
        # Exact entity questions are already fully represented by entity rows;
        # unrelated rich-text hits only distract the small reader model.
        rich = [] if identifiers else self._rich_rows(vector, 5)
        context = self._render(fused, rich, "HYBRID RAG BM25 + DENSE RRF EVIDENCE")
        return context, {
            "method": "bm25_dense_rrf_query_focused_v2",
            "dense_candidates": len(dense), "sparse_candidates": len(sparse),
            "fused_entity_count": len(fused), "dense_text_count": len(rich),
            "exact_identifiers": identifiers,
            "query_focused_rerank": True,
            "rrf_k": 60, "graph_traversal": False, "answer_keys_used": False,
        }

    @classmethod
    def _hypothetical_document(cls, question: str, *, model: str, timeout: int) -> tuple[str, float]:
        """Generate HyDE's fictional document; it is never passed to the answer reader."""
        identifiers = cls._query_identifiers(question)
        identifier_instruction = ", ".join(identifiers) if identifiers else "yok"
        output_schema = {
            "type": "object",
            "properties": {"passage": {"type": "string"}},
            "required": ["passage"],
            "additionalProperties": False,
        }
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Yalnızca belge erişimi için tek, kısa bir varsayımsal MOF veri kaydı yaz. "
                        "Soruyu cevaplamaya çalışma. Bilinmeyen CSD, DOI ve sayılar yerine sırasıyla "
                        "[CSD_REFCODE], [DOI] ve [VALUE] yer tutucularını kullan; asla örnek değer uydurma. "
                        "Sorudaki terimleri, özellik adlarını, birimleri ve ilişki sözcüklerini aynen koru. "
                        "Düşünme süreci, açıklama, başlık, seçenek listesi veya 'bilmiyorum' yazma. "
                        "passage alanı 40-90 kelimelik, arama belgesine benzeyen tek paragraf olsun. "
                        f"Aynen korunması gereken tanımlayıcılar: {identifier_instruction}."
                    ),
                },
                {"role": "user", "content": question},
            ],
            "stream": False,
            "think": False,
            "format": output_schema,
            "options": {"temperature": 0, "num_predict": 180, "num_ctx": 4096},
        }
        request = urllib.request.Request(
            fair.DEFAULT_OLLAMA_URL,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"HyDE hypothetical-document generation failed: {exc}") from exc
        elapsed = time.perf_counter() - started
        raw_document = str(result.get("message", {}).get("content", "")).strip()
        try:
            parsed = json.loads(raw_document)
            document = str(parsed.get("passage", "")).strip()
        except (json.JSONDecodeError, AttributeError):
            # Small local models can hit the token cap before closing otherwise
            # valid JSON. Recover only the passage string, never the wrapper.
            recovered = re.search(r'"passage"\s*:\s*"(.*)', raw_document, flags=re.I | re.S)
            document = recovered.group(1) if recovered else raw_document
            document = document.rsplit('"', 1)[0] if '"' in document else document
            document = re.sub(r"<think>.*?</think>", " ", document, flags=re.I | re.S).strip()
        document = document.replace("\\n", " ").replace("\\\"", '"')
        # Remove invented identifiers/numbers while retaining literals supplied
        # by the actual query. HyDE text is a retrieval query, not evidence.
        original_normalized = fair.normalized_text(question)
        document = re.sub(
            r"10\.\d{4,9}/[-._;()/:A-Z0-9]+",
            lambda match: match.group(0) if fair.normalized_text(match.group(0)) in original_normalized else "[DOI]",
            document, flags=re.I,
        )
        document = re.sub(r"\bCSD[-\s]?\d{3,}\b", "[CSD_REFCODE]", document, flags=re.I)
        words = document.split()
        document = " ".join(words[:90]).strip(" }\"")
        if not document:
            raise RuntimeError("HyDE hypothetical-document generation returned empty text")
        missing = [value for value in identifiers if fair.normalized_text(value) not in fair.normalized_text(document)]
        if missing:
            document = f"{document} Tanımlayıcılar: {'; '.join(missing)}."
        return document, elapsed

    def hyde(self, question: str, *, model: str, timeout: int) -> tuple[str, dict[str, Any]]:
        """Identifier-preserving HyDE with query/document rank fusion."""
        hypothetical, generation_seconds = self._hypothetical_document(
            question, model=model, timeout=timeout,
        )
        hypothetical_vector = self._embed(hypothetical)
        question_vector = self._embed(question)
        hypothetical_dense = self._dense_rows(hypothetical_vector, 40)
        question_dense = self._dense_rows(question_vector, 40)
        sparse = self._bm25(question, 40)
        identifiers = self._query_identifiers(question)
        candidates: dict[str, dict[str, Any]] = {}
        scores: dict[str, float] = defaultdict(float)
        for weight, result in ((1.0, hypothetical_dense), (1.25, question_dense), (1.5, sparse)):
            for rank, row in enumerate(result, start=1):
                row_id = str(row["id"])
                candidates[row_id] = row
                scores[row_id] += weight / (60.0 + rank)
        for row_id, row in candidates.items():
            haystack = fair.normalized_text(f"{row['title']} {row['description']}")
            scores[row_id] += 0.25 * sum(
                fair.normalized_text(value) in haystack for value in identifiers
            )
        ordered = sorted(candidates, key=lambda row_id: scores[row_id], reverse=True)
        entity_limit = 6 if identifiers else 8
        dense = [candidates[row_id] for row_id in ordered[:entity_limit]]
        semantic_query = any(
            cue in fair.normalized_text(question)
            for cue in ("yayin", "doi", "literatur", "sentez", "uygulama", "su kararliligi")
        )
        if semantic_query and not identifiers:
            rich = self._semantic_rich_rows(question, question_vector, hypothetical_vector, 1)
            # Rich records already contain identity, literature facts and typed
            # profiles. Putting unrelated dense entities before them caused the
            # 4B reader to anchor on the wrong MOF.
            dense = []
        else:
            rich = []
        context = self._render(dense, rich, "IDENTIFIER-PRESERVING HYDE V2 REAL-CORPUS EVIDENCE")
        return context, {
            "method": "identifier_preserving_hyde_v2_query_document_rrf",
            "hypothetical_document_used_as_answer_evidence": False,
            "hypothetical_document_sha256": hashlib.sha256(hypothetical.encode()).hexdigest(),
            "hypothetical_document_preview": hypothetical[:1000],
            "hypothetical_generation_seconds": round(generation_seconds, 3),
            "original_question_preserved": True,
            "exact_identifiers": identifiers,
            "hypothetical_candidates": len(hypothetical_dense),
            "question_candidates": len(question_dense),
            "sparse_candidates": len(sparse),
            "dense_entity_count": len(dense), "dense_text_count": len(rich),
            "graph_traversal": False, "answer_keys_used": False,
        }


def checkpoint_path(system: str, run_name: str = RUN_NAME) -> Path:
    return RESULTS / f"mof_1100_{run_name}_{system}.jsonl"


def load_rows(path: Path) -> list[dict[str, Any]]:
    return fair.checkpoint_rows(path)


async def run_retrieval_system(
    system: str, cases: Sequence[dict[str, Any]], retriever: DenseSparseRetriever,
    *, model: str, timeout: int, run_name: str, resume: bool,
) -> list[dict[str, Any]]:
    path = checkpoint_path(system, run_name)
    existing = {row["id"]: row for row in load_rows(path)} if resume else {}
    for position, case in enumerate(cases, 1):
        if case["id"] in existing:
            print(f"[{SHORT[system]}] {position}/{len(cases)} {case['id']} resumed", flush=True)
            continue
        started = datetime.now(timezone.utc)
        if system == SYSTEM_VECTOR:
            context, meta = retriever.vector(str(case["question"]))
        elif system == SYSTEM_HYBRID:
            context, meta = retriever.hybrid(str(case["question"]))
        elif system == SYSTEM_HYDE:
            context, meta = retriever.hyde(
                str(case["question"]), model=model, timeout=timeout,
            )
        else:
            raise ValueError(f"Unsupported retrieval system: {system}")
        diagnostics = fair.evidence_diagnostics(case, context)
        answer = await asyncio.to_thread(
            fair.ollama_chat, case=case, evidence=context, model=model,
            api_url=fair.DEFAULT_OLLAMA_URL, timeout=timeout,
        )
        if system == SYSTEM_HYDE:
            answer["answer_generation_seconds"] = answer["seconds"]
            answer["seconds"] = round(
                float(answer["seconds"]) + float(meta["hypothetical_generation_seconds"]), 3
            )
        row = {
            "timestamp": started.isoformat(), "id": case["id"],
            "category": case["category"], "subcategory": case["subcategory"],
            "system": system, "model": model, "question": case["question"],
            **answer,
            "evidence": {**meta, **diagnostics, "characters": len(context),
                         "sha256": hashlib.sha256(context.encode()).hexdigest(),
                         "preview": context[:2000]},
        }
        fair.append_checkpoint(path, row)
        existing[case["id"]] = row
        print(f"[{SHORT[system]}] {position}/{len(cases)} {case['id']} {answer['seconds']:.3f}s", flush=True)
    return [existing[case["id"]] for case in cases]


def existing_paths(run_name: str) -> dict[str, Path]:
    return {
        SYSTEM_VECTOR: checkpoint_path(SYSTEM_VECTOR, RUN_NAME),
        SYSTEM_HYBRID: checkpoint_path(SYSTEM_HYBRID, "router_v2"),
        SYSTEM_HYDE: checkpoint_path(SYSTEM_HYDE, run_name),
        SYSTEM_GRAPH: RESULTS / "mof_1100_diversity_v1_1100_graphrag_context_qwen.jsonl",
        SYSTEM_STRUCTURED: RESULTS / "mof_1100_diversity_v1_1100_structured_context_qwen.jsonl",
    }


def question_features(case: Mapping[str, Any]) -> dict[str, float]:
    """Question-only features; no gold answers or system outcomes are exposed."""
    text = fair.normalized_text(case["question"])
    terms = tokens(text)
    cues = {
        "comparison_cue": ("karsilastir", "hangisi", "ustunde", "altinda", "fark"),
        "aggregation_cue": ("ortalama", "en yuksek", "en dusuk", "kac", "aralik", "korelasyon", "yuzde"),
        "cross_cue": ("iki", "birlikte", "hem", "diger", "profil", "descriptor", "ozellik"),
        "literature_cue": ("yayin", "doi", "literatur", "sentez", "uygulama", "su kararliligi"),
    }
    result = {name: float(any(cue in text for cue in values)) for name, values in cues.items()}
    result.update({
        "token_count": min(len(terms), 80) / 80.0,
        "number_count": min(len(re.findall(r"[-+]?\d+(?:[.,]\d+)?", text)), 6) / 6.0,
        "quoted_count": min(len(re.findall(r"'[^']+'", str(case["question"]))), 4) / 4.0,
        "csd_cue": float("csd" in text), "alias_cue": float("takma ad" in text or "adli mof" in text),
    })
    return result


class CentroidRouter:
    """Small dependency-free classifier selecting a method from question features."""

    def __init__(self) -> None:
        self.feature_names: list[str] = []
        self.centroids: dict[str, np.ndarray] = {}
        self.priors: dict[str, float] = {}

    def fit(self, cases: Sequence[Mapping[str, Any]], labels: Sequence[str]) -> None:
        self.feature_names = list(question_features(cases[0]))
        matrix = np.asarray([[question_features(case)[name] for name in self.feature_names] for case in cases])
        for method in METHODS:
            selected = matrix[np.asarray(labels) == method]
            if len(selected):
                self.centroids[method] = selected.mean(axis=0)
                self.priors[method] = len(selected) / len(labels)

    def predict(self, case: Mapping[str, Any]) -> tuple[str, float]:
        vector = np.asarray([question_features(case)[name] for name in self.feature_names])
        distances = {method: float(np.linalg.norm(vector - center)) for method, center in self.centroids.items()}
        ranked = sorted(distances, key=lambda method: (distances[method], -self.priors[method]))
        if not ranked:
            return SYSTEM_GRAPH, 0.0
        confidence = 1.0 if len(ranked) == 1 else max(0.0, min(1.0, distances[ranked[1]] - distances[ranked[0]]))
        return ranked[0], confidence


class TextNgramRouter:
    """Interpretable multinomial NB router over question unigrams/bigrams."""

    def __init__(self) -> None:
        self.class_counts: Counter[str] = Counter()
        self.feature_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.totals: Counter[str] = Counter()
        self.vocabulary: set[str] = set()

    @staticmethod
    def features(case: Mapping[str, Any]) -> list[str]:
        words = tokens(case["question"])
        values = [f"u:{word}" for word in words]
        values += [f"b:{left}_{right}" for left, right in zip(words, words[1:])]
        structural = question_features(case)
        values += [f"s:{name}" for name, value in structural.items() if name.endswith("_cue") and value]
        return values

    def fit(self, cases: Sequence[Mapping[str, Any]], labels: Sequence[str]) -> None:
        for case, label in zip(cases, labels):
            self.class_counts[label] += 1
            counts = Counter(self.features(case))
            self.feature_counts[label].update(counts)
            self.totals[label] += sum(counts.values())
            self.vocabulary.update(counts)

    def predict(self, case: Mapping[str, Any]) -> tuple[str, float]:
        counts = Counter(self.features(case)); total_examples = sum(self.class_counts.values())
        scored: dict[str, float] = {}
        size = max(1, len(self.vocabulary))
        for method, class_count in self.class_counts.items():
            score = math.log((class_count + 1) / (total_examples + len(self.class_counts)))
            denominator = self.totals[method] + size
            for feature, frequency in counts.items():
                score += frequency * math.log((self.feature_counts[method][feature] + 1) / denominator)
            scored[method] = score
        ranked = sorted(scored, key=scored.get, reverse=True)
        if not ranked:
            return SYSTEM_GRAPH, 0.0
        margin = 99.0 if len(ranked) == 1 else scored[ranked[0]] - scored[ranked[1]]
        confidence = 1.0 / (1.0 + math.exp(-min(30.0, margin)))
        return ranked[0], confidence


def deterministic_split(case: Mapping[str, Any]) -> str:
    """Stable 70/15/15 split stratified inside each template family."""
    value = int(hashlib.sha256(f"router-v1|{case['subcategory']}|{case['id']}".encode()).hexdigest()[:8], 16) % 100
    return "train" if value < 70 else "validation" if value < 85 else "test"


def inferred_intent(question: str) -> str:
    """Infer the routing intent from the deployable input: question text only."""
    text = fair.normalized_text(question)
    aggregation = (
        "ortalama", "en yuksek", "en dusuk", "maksimum", "minimum",
        "korelasyon", "kac ", "sayisi", "yuzde", "dagilim", "aralik", "kapsam",
    )
    if any(cue in text for cue in aggregation):
        return "aggregation"
    # Strong literature/synthesis cues identify semantic retrieval even when
    # Turkish question wording also contains the generic word "hangisi".
    if any(cue in text for cue in ("yayin", "literatur", "sentez", "uygulama")):
        return "semantic"
    if any(cue in text for cue in ("karsilastir", "hangisi", "ustunde", "altinda")):
        return "comparison"
    if any(cue in text for cue in ("takma ad", "adindan", "giderek", "uzerinden")):
        return "multi_hop"
    return "direct_lookup"


def graph_output_incomplete(method_payload: Mapping[str, Any], expected_fields: Iterable[str]) -> bool:
    prediction = method_payload.get("prediction")
    if method_payload.get("parse_error") is not None or not isinstance(prediction, Mapping):
        return True
    if prediction.get("answerable") is False:
        return True
    return any(prediction.get(field) is None for field in expected_fields)


def safe_router_choice(row: Mapping[str, Any]) -> tuple[str, str]:
    """Graph-first cascade calibrated without inspecting answer correctness."""
    intent = inferred_intent(str(row["question"]))
    if intent == "aggregation":
        return SYSTEM_STRUCTURED, "aggregation_to_structured"
    graph = row["methods"][SYSTEM_GRAPH]
    if graph_output_incomplete(graph, row["expected"].keys()):
        return SYSTEM_STRUCTURED, "incomplete_graph_to_structured"
    return SYSTEM_GRAPH, "graph_default"


def best_method(scores: Mapping[str, Mapping[str, Any]], *, latency_tiebreak: bool = True) -> str:
    return max(
        METHODS,
        key=lambda method: (
            int(bool(scores[method]["exact"])),
            float(scores[method].get("field_accuracy") or 0.0),
            -float(scores[method].get("seconds") or 1e9) if latency_tiebreak else 0.0,
        ),
    )


def aggregate_binary(values: Iterable[bool]) -> dict[str, Any]:
    values = list(values)
    correct = sum(values)
    return {"count": len(values), "correct": correct, "accuracy": correct / len(values) if values else None}


def analyze(run_name: str = RUN_NAME) -> dict[str, Any]:
    benchmark = fair.load_benchmark(BENCHMARK)
    cases = list(benchmark["cases"])
    case_by_id = {case["id"]: case for case in cases}
    rows_by_system: dict[str, dict[str, dict[str, Any]]] = {}
    for system, path in existing_paths(run_name).items():
        rows = load_rows(path)
        by_id = {row["id"]: row for row in rows}
        missing = sorted(set(case_by_id) - set(by_id))
        if missing:
            raise ValueError(f"{SHORT[system]} için {len(missing)} sonuç eksik: {missing[:8]}")
        rows_by_system[system] = by_id

    combined: list[dict[str, Any]] = []
    for case in cases:
        primary, flags = intent_labels(case)
        method_payload: dict[str, Any] = {}
        for method in METHODS:
            raw = rows_by_system[method][case["id"]]
            score = fair.score_case(case, raw)
            method_payload[method] = {
                "prediction": raw.get("prediction"), "raw_response": raw.get("raw_response"),
                "parse_error": raw.get("parse_error"), **score,
            }
        combined.append({
            "id": case["id"], "question": case["question"],
            "category": case["category"], "subcategory": case["subcategory"],
            "access_scope": case.get("access_scope"), "primary_intent": primary,
            "intent_flags": flags, "split": deterministic_split(case),
            "expected": case["expected"], "methods": method_payload,
            "oracle_method": best_method(method_payload),
            "oracle_exact": any(method_payload[method]["exact"] for method in METHODS),
        })

    train = [case_by_id[row["id"]] for row in combined if row["split"] == "train"]
    train_rows = [row for row in combined if row["split"] == "train"]
    labels = [row["oracle_method"] for row in train_rows]
    router = TextNgramRouter(); router.fit(train, labels)
    for row in combined:
        selected, confidence = router.predict(case_by_id[row["id"]])
        row["learned_router_method"] = selected
        row["learned_router_confidence"] = round(confidence, 6)
        row["learned_router_exact"] = row["methods"][selected]["exact"]
        safe_method, reason = safe_router_choice(row)
        row["router_method"] = safe_method
        row["router_reason"] = reason
        row["router_confidence"] = 1.0
        row["router_exact"] = row["methods"][safe_method]["exact"]
        row["router_field_accuracy"] = row["methods"][safe_method]["field_accuracy"]

    # Harder discovery test: entire question-template families are unseen in training.
    subcategories = sorted({str(row["subcategory"]) for row in combined})
    held_out = {
        value for value in subcategories
        if int(hashlib.sha256(f"template-holdout|{value}".encode()).hexdigest()[:8], 16) % 5 == 0
    }
    template_train_rows = [row for row in combined if row["subcategory"] not in held_out]
    template_router = TextNgramRouter()
    template_router.fit(
        [case_by_id[row["id"]] for row in template_train_rows],
        [row["oracle_method"] for row in template_train_rows],
    )
    for row in combined:
        selected, confidence = template_router.predict(case_by_id[row["id"]])
        row["template_ood"] = row["subcategory"] in held_out
        row["template_router_method"] = selected
        row["template_router_confidence"] = round(confidence, 6)
        row["template_router_exact"] = row["methods"][selected]["exact"]

    def subset_summary(selected: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        system_rows = {
            method: aggregate_binary(row["methods"][method]["exact"] for row in selected)
            for method in METHODS
        }
        for method, result in system_rows.items():
            durations = [float(row["methods"][method].get("seconds") or 0.0) for row in selected]
            result["mean_seconds"] = sum(durations) / len(durations) if durations else None
        router_durations = [
            float(row["methods"][row["router_method"]].get("seconds") or 0.0) for row in selected
        ]
        router_result = aggregate_binary(row["router_exact"] for row in selected)
        router_result["mean_seconds"] = sum(router_durations) / len(router_durations) if router_durations else None
        return {
            "systems": system_rows,
            "best_single": max(METHODS, key=lambda method: sum(row["methods"][method]["exact"] for row in selected)),
            "router": router_result,
            "oracle": aggregate_binary(row["oracle_exact"] for row in selected),
            "router_choices": dict(Counter(row["router_method"] for row in selected)),
        }

    graph_failure_rescue: dict[str, Any] = {}
    for intent in sorted({row["primary_intent"] for row in combined}):
        failed = [row for row in combined if row["primary_intent"] == intent and not row["methods"][SYSTEM_GRAPH]["exact"]]
        graph_failure_rescue[intent] = {
            "graphrag_failures": len(failed),
            "rescued_by": {
                method: sum(row["methods"][method]["exact"] for row in failed)
                for method in (SYSTEM_VECTOR, SYSTEM_HYBRID, SYSTEM_HYDE, SYSTEM_STRUCTURED)
            },
            "rescued_by_any": sum(
                any(row["methods"][method]["exact"] for method in (SYSTEM_VECTOR, SYSTEM_HYBRID, SYSTEM_HYDE, SYSTEM_STRUCTURED))
                for row in failed
            ),
        }

    payload = {
        "schema_version": "1.0", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": str(BENCHMARK), "question_count": len(combined),
        "method_labels": SHORT,
        "methodology": {
            "learned_router_inputs": "question text features only",
            "safe_router_inputs": "question text plus GraphRAG output completeness; no gold correctness",
            "gold_or_prediction_leakage": False,
            "split": "stable 70/15/15 within subcategory",
            "oracle_is_upper_bound_not_deployable": True,
            "primary_metric": "canonical exact accuracy",
            "structured_is_not_neo4j": True,
            "hyde_hypothetical_text_is_retrieval_only": True,
        },
        "overall": subset_summary(combined),
        "by_split": {split: subset_summary([row for row in combined if row["split"] == split]) for split in ("train", "validation", "test")},
        "by_intent": {intent: subset_summary([row for row in combined if row["primary_intent"] == intent]) for intent in sorted({row["primary_intent"] for row in combined})},
        "graphrag_failure_rescue": graph_failure_rescue,
        "template_ood": {
            "held_out_subcategories": sorted(held_out),
            "result": aggregate_binary(row["template_router_exact"] for row in combined if row["template_ood"]),
            "best_single_on_same_questions": {
                method: aggregate_binary(row["methods"][method]["exact"] for row in combined if row["template_ood"])
                for method in METHODS
            },
        },
        "rows": combined,
    }
    RESULTS.mkdir(exist_ok=True)
    json_path = RESULTS / f"mof_1100_{run_name}_router_analysis.json"
    csv_path = RESULTS / f"mof_1100_{run_name}_all_methods.csv"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["id", "question", "category", "subcategory", "access_scope", "primary_intent", "intent_flags", "split", "expected"]
        for method in METHODS:
            prefix = SHORT[method].lower()
            fields += [f"{prefix}_prediction", f"{prefix}_exact", f"{prefix}_field_accuracy", f"{prefix}_seconds"]
        fields += ["oracle_method", "oracle_exact", "learned_router_method", "learned_router_confidence",
                   "learned_router_exact", "router_method", "router_reason", "router_confidence", "router_exact",
                   "template_ood", "template_router_method", "template_router_confidence", "template_router_exact"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in combined:
            flat = {key: row[key] for key in fields if key in row}
            flat["intent_flags"] = "|".join(row["intent_flags"])
            flat["expected"] = json.dumps(row["expected"], ensure_ascii=False, sort_keys=True)
            for method in METHODS:
                prefix = SHORT[method].lower(); item = row["methods"][method]
                flat[f"{prefix}_prediction"] = json.dumps(item["prediction"], ensure_ascii=False, sort_keys=True)
                flat[f"{prefix}_exact"] = item["exact"]
                flat[f"{prefix}_field_accuracy"] = item["field_accuracy"]
                flat[f"{prefix}_seconds"] = item["seconds"]
            writer.writerow(flat)
    print(json.dumps({"json": str(json_path), "csv": str(csv_path), "overall": payload["overall"], "test": payload["by_split"]["test"]}, ensure_ascii=False, indent=2))
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "analyze", "smoke"), nargs="?", default="run")
    parser.add_argument("--system", choices=("vector", "hybrid", "hyde", "both", "all"), default="both")
    parser.add_argument("--model", default=fair.DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids", nargs="*", default=[])
    parser.add_argument("--run-name", default=RUN_NAME)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


async def async_main(args: argparse.Namespace) -> None:
    if args.command == "analyze":
        analyze(args.run_name); return
    benchmark = fair.load_benchmark(BENCHMARK)
    limit = 4 if args.command == "smoke" and args.limit is None else args.limit
    cases = fair.selected_cases(benchmark, args.ids, limit)
    retriever = DenseSparseRetriever()
    systems = {
        "vector": [SYSTEM_VECTOR], "hybrid": [SYSTEM_HYBRID], "hyde": [SYSTEM_HYDE],
        "both": [SYSTEM_VECTOR, SYSTEM_HYBRID],
        "all": [SYSTEM_VECTOR, SYSTEM_HYBRID, SYSTEM_HYDE],
    }[args.system]
    for system in systems:
        await run_retrieval_system(system, cases, retriever, model=args.model, timeout=args.timeout,
                                   run_name=args.run_name, resume=not args.no_resume)
    if len(cases) == benchmark["question_count"] and args.system in {"hyde", "all"}:
        analyze(args.run_name)


if __name__ == "__main__":
    asyncio.run(async_main(parse_args()))
