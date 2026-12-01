"""Build a compact semantic index over public rich-demo GraphRAG text units."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lancedb
import pandas as pd
import requests

from expanded_embeddings import embed_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("mof_graphrag_expanded/output"))
    parser.add_argument("--endpoint", default="http://localhost:11434/api/embed")
    parser.add_argument("--model", default="embeddinggemma")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    relationships = pd.read_parquet(args.output / "relationships.parquet")
    text_units = pd.read_parquet(args.output / "text_units.parquet").set_index("id")
    rich_targets = ("EXPERIMENTAL_OBSERVATION::", "APPLICATION_OBSERVATION::", "SYNTHESIS_OBSERVATION::")
    rich = relationships[
        relationships["source"].str.startswith("MOF::")
        & relationships["target"].str.startswith(rich_targets)
    ].copy()
    rows: list[dict] = []
    for relation in rich.itertuples(index=False):
        text_id = relation.text_unit_ids[0]
        evidence = str(text_units.loc[text_id, "text"])
        rows.append({
            "id": str(text_id),
            "text": f"{relation.description} Literature evidence: {evidence}",
            "source": str(relation.source),
            "target": str(relation.target),
            "relationship_id": str(relation.id),
        })

    session = requests.Session()
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset : offset + args.batch_size]
        vectors = embed_batch(session, args.endpoint, args.model, [row["text"] for row in batch], 180)
        for row, vector in zip(batch, vectors, strict=True):
            row["vector"] = vector
        print(f"Embedded {min(offset + len(batch), len(rows))}/{len(rows)} rich evidence rows", flush=True)
    db = lancedb.connect(args.output / "lancedb")
    table = db.create_table("rich_evidence", data=rows, mode="overwrite")
    table.create_index(vector_column_name="vector", index_type="IVF_FLAT", num_partitions=16)
    source_rows = []
    for source, frame in pd.DataFrame(rows).groupby("source"):
        source_rows.append({"id": source, "source": source, "text": " ".join(frame["text"].tolist())[:12000]})
    for offset in range(0, len(source_rows), args.batch_size):
        batch = source_rows[offset : offset + args.batch_size]
        vectors = embed_batch(session, args.endpoint, args.model, [row["text"] for row in batch], 180)
        for row, vector in zip(batch, vectors, strict=True):
            row["vector"] = vector
    source_table = db.create_table("rich_source", data=source_rows, mode="overwrite")
    source_table.create_index(vector_column_name="vector", index_type="IVF_FLAT", num_partitions=8)
    manifest = {"model": args.model, "text_unit_rows": len(rows), "source_rows": len(source_rows), "source": "GraphRAG rich-demo text_units", "answer_keys_used": False}
    (args.output / "rich_evidence_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
