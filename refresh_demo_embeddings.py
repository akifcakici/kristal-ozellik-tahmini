"""Refresh only rich-demo MOF vectors after adding literature evidence to descriptions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lancedb
import pandas as pd
import requests
from graphrag_vectors import VectorStoreDocument
from graphrag_vectors.lancedb import LanceDBVectorStore

from expanded_embeddings import embed_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("mof_graphrag_expanded/output_v4"))
    parser.add_argument("--demo", type=Path, default=Path("data/mof_chemunity/demo.json"))
    parser.add_argument("--endpoint", default="http://localhost:11434/api/embed")
    parser.add_argument("--model", default="embeddinggemma")
    args = parser.parse_args()

    demo = json.loads(args.demo.read_text(encoding="utf-8"))
    refcodes = {str(row["refcode"]).strip().upper() for row in demo}
    entities = pd.read_parquet(args.output / "entities.parquet")
    entity_refcodes = entities["title"].astype(str).str.removeprefix("MOF::").str.upper()
    selected = entities[
        entities["type"].eq("MOF") & entity_refcodes.isin(refcodes)
    ].sort_values("id")
    if len(selected) != len(refcodes):
        raise ValueError(f"Expected {len(refcodes)} demo MOFs, found {len(selected)}")

    vectors = embed_batch(
        requests.Session(),
        args.endpoint,
        args.model,
        [f"{row.title}: {row.description}" for row in selected.itertuples(index=False)],
        180,
    )
    database_path = args.output / "lancedb"
    table = lancedb.connect(database_path).open_table("entity_description")
    ids = [str(value) for value in selected["id"]]
    quoted = ",".join("'" + value.replace("'", "''") + "'" for value in ids)
    table.delete(f"id IN ({quoted})")
    store = LanceDBVectorStore(db_uri=str(database_path), index_name="entity_description", vector_size=768)
    store.connect()
    store.load_documents(
        [VectorStoreDocument(id=entity_id, vector=vector) for entity_id, vector in zip(ids, vectors, strict=True)]
    )
    final_count = lancedb.connect(database_path).open_table("entity_description").count_rows()
    expected = int(entities[entities["type"].isin(["MOF", "MOF_ALIAS"])].shape[0])
    if final_count != expected:
        raise ValueError(f"Vector count {final_count} != expected {expected}")
    build_manifest = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
    embedding_manifest = {
        "build_id": build_manifest["build_id"],
        "model": args.model,
        "endpoint": args.endpoint,
        "vector_size": 768,
        "entity_types": ["MOF", "MOF_ALIAS"],
        "entity_vectors": final_count,
        "mof_vectors": int(entities["type"].eq("MOF").sum()),
        "alias_vectors": int(entities["type"].eq("MOF_ALIAS").sum()),
        "reused_unchanged_vectors": final_count - len(ids),
        "refreshed_demo_mof_vectors": len(ids),
    }
    (args.output / "embedding_manifest.json").write_text(json.dumps(embedding_manifest, indent=2), encoding="utf-8")
    (args.output / "embedding_progress.json").write_text(json.dumps({**embedding_manifest, "completed": final_count, "total": final_count, "finished": True}, indent=2), encoding="utf-8")
    print(json.dumps({"refreshed_demo_mof_vectors": len(ids), "total_vectors": final_count}, indent=2))


if __name__ == "__main__":
    main()
