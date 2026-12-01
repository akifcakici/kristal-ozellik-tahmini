"""Create/resume the full-open-data MOF entity LanceDB index with Ollama."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests


def embed_batch(
    session: requests.Session,
    endpoint: str,
    model: str,
    texts: list[str],
    timeout: int,
    retries: int = 4,
) -> list[list[float]]:
    error: Exception | None = None
    for attempt in range(retries):
        try:
            response = session.post(
                endpoint,
                json={"model": model, "input": texts},
                timeout=timeout,
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            vectors = payload.get("embeddings")
            if not isinstance(vectors, list) or len(vectors) != len(texts):
                raise ValueError(
                    f"Unexpected Ollama embedding response: {list(payload)[:8]}"
                )
            return vectors
        except (requests.RequestException, ValueError) as exc:
            error = exc
            if attempt + 1 < retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"Embedding request failed after {retries} attempts: {error}")


def existing_ids(db_uri: Path, table_name: str) -> set[str]:
    if not db_uri.exists():
        return set()
    import lancedb
    database = lancedb.connect(db_uri)
    if table_name not in database.table_names():
        return set()
    table = database.open_table(table_name)
    return set(table.to_pandas()["id"].astype(str))


def build(args: argparse.Namespace) -> dict[str, Any]:
    import lancedb
    from graphrag_vectors.lancedb import LanceDBVectorStore
    from graphrag_vectors.vector_store import VectorStoreDocument
    started = time.perf_counter()
    output = args.output
    manifest_path = output / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Expanded build manifest not found: {manifest_path}")
    build_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entities = pd.read_parquet(output / "entities.parquet")
    # MOF profiles support property/refcode queries. Separate alias vectors are
    # required because long computational profiles can otherwise suppress a
    # short published name; GraphRAG then follows ALIAS_OF to the canonical MOF.
    entity_types = ["MOF", "MOF_ALIAS"]
    selected = entities.loc[entities["type"].isin(entity_types)].copy()
    selected = selected.sort_values("id")

    db_uri = output / "lancedb"
    table_name = "entity_description"
    done = existing_ids(db_uri, table_name) if args.resume else set()
    progress_path = output / "embedding_progress.json"
    if done and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("build_id") != build_manifest.get("build_id"):
            raise SystemExit(
                "Existing vectors belong to another graph build. Remove the "
                "expanded output/lancedb directory and run embeddings again."
            )
    elif done:
        raise SystemExit(
            "Existing vectors have no build provenance. Remove the expanded "
            "output/lancedb directory and run embeddings again."
        )

    progress_path.write_text(
        json.dumps(
            {
                "build_id": build_manifest["build_id"],
                "model": args.model,
                "vector_size": args.vector_size,
                "entity_types": entity_types,
                "completed": len(done),
                "total": len(selected),
                "finished": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if not done:
        store = LanceDBVectorStore(
            db_uri=str(db_uri),
            index_name=table_name,
            vector_size=args.vector_size,
        )
        store.connect()
        store.create_index()
    else:
        store = LanceDBVectorStore(
            db_uri=str(db_uri),
            index_name=table_name,
            vector_size=args.vector_size,
        )
        store.connect()

    pending = selected.loc[~selected["id"].astype(str).isin(done)]
    session = requests.Session()
    total = len(selected)
    for offset in range(0, len(pending), args.batch_size):
        batch = pending.iloc[offset : offset + args.batch_size]
        texts = [
            f"{row.title}: {row.description}" for row in batch.itertuples(index=False)
        ]
        vectors = embed_batch(
            session, args.endpoint, args.model, texts, args.timeout
        )
        if any(len(vector) != args.vector_size for vector in vectors):
            dimensions = sorted({len(vector) for vector in vectors})
            raise ValueError(
                f"Embedding dimension mismatch; expected {args.vector_size}, got {dimensions}"
            )
        documents = [
            VectorStoreDocument(id=str(entity_id), vector=vector)
            for entity_id, vector in zip(batch["id"], vectors, strict=True)
        ]
        store.load_documents(documents)
        completed = len(done) + min(offset + len(batch), len(pending))
        if completed % 500 < args.batch_size or completed == total:
            elapsed = max(0.001, time.perf_counter() - started)
            print(
                f"Embedded {completed}/{total} MOF and alias entities "
                f"({completed / elapsed:.1f} rows/s)",
                flush=True,
            )
        progress_path.write_text(
            json.dumps(
                {
                    "build_id": build_manifest["build_id"],
                    "model": args.model,
                    "vector_size": args.vector_size,
                    "entity_types": entity_types,
                    "completed": completed,
                    "total": total,
                    "finished": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    database = lancedb.connect(db_uri)
    table = database.open_table(table_name)
    final_count = table.count_rows()
    if final_count != total:
        raise ValueError(f"LanceDB row count {final_count} != selected entity count {total}")
    table.optimize()
    stats = {
        "build_id": build_manifest["build_id"],
        "model": args.model,
        "endpoint": args.endpoint,
        "vector_size": args.vector_size,
        "entity_types": entity_types,
        "entity_vectors": final_count,
        "mof_vectors": int(selected["type"].eq("MOF").sum()),
        "alias_vectors": int(selected["type"].eq("MOF_ALIAS").sum()),
        "resumed_existing_vectors": len(done),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (output / "embedding_manifest.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    progress_path.write_text(
        json.dumps({**stats, "completed": final_count, "total": total, "finished": True}, indent=2),
        encoding="utf-8",
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("mof_graphrag_expanded/output")
    )
    parser.add_argument("--endpoint", default="http://localhost:11434/api/embed")
    parser.add_argument("--model", default="embeddinggemma")
    parser.add_argument("--vector-size", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(build(parse_args()), indent=2))
