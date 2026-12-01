"""Build a reproducible full-open-data MOF-ChemUnity GraphRAG snapshot.

The public release contains five complementary sources:

* 15,143 CSD/name/reference mappings,
* 20,523 computational-property rows,
* 14,277 RAC/geometric-descriptor rows,
* 1,803 water-stability observations, and
* a rich 100-record demonstration JSON.

This pipeline outer-joins those sources without pretending that the unpublished
70k extracted properties are available.  IDs depend on natural keys rather than
input order, duplicate edges are removed, conflicts are preserved, and every
build records source hashes and coverage in a manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import shutil
import time
import uuid
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd


NAMESPACE = uuid.UUID("72eb56cf-a179-4934-a66c-9ee24bcbbca1")
SOURCE_RELEASE = (
    "MOF-ChemUnity public data, Git commit "
    "a01304ca91ef020a349d7e353d67435394dc04e6"
)

# Four published mapping codes differ from the official computational table.
# We preserve the original code in the normalized mapping table and use the
# corrected code as the canonical graph key.
REFCODE_CORRECTIONS = {
    "EMUYA": "EMUYAM",
    "OWZEW01": "OWEZEW01",
    "IPWOA": "IPOWOA",
    "OPCUY": "OPUCUY",
}

DESCRIPTOR_GRAPH_FIELDS = [
    "Unitcell_volume",
    "Density",
    "POAV_A^3",
    "POAV_Volume_fraction",
    "POAV_cm^3/g",
    "PONAV_A^3",
    "PONAV_Volume_fraction",
    "PONAV_cm^3/g",
    "ASA_A^2",
    "ASA_m^2/cm^3",
    "ASA_m^2/g",
    "NASA_A^2",
    "NASA_m^2/cm^3",
    "NASA_m^2/g",
    "Largest_included_sphere",
    "Largest_free_sphere",
    "Largest_included_sphere_along_free_path",
]

# Schema-level summaries support general aggregate questions without injecting
# benchmark-specific answers into community reports.
GLOBAL_AGGREGATE_FIELDS = [
    "Largest included sphere diameter (A)",
    "Total volumetric surface area (m^2/m^3)",
    "CO2 uptake at LP (mol/kg)",
    "CO2 uptake at HP (mol/kg)",
    "CH4 uptake at HP (mol/kg)",
    "logKH_CO2",
    "Band gap (eV)",
    "density [g/cm^3]",
    "total_SA_gravimetric",
    "pure_CO2_kH",
    "pure_methane_kH",
    "CH4HPSTP",
]


def clean(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def norm(value: Any) -> str:
    return clean(value).casefold()


def canonical_refcode(value: Any) -> str:
    original = clean(value).upper()
    return REFCODE_CORRECTIONS.get(original, original)


def stable_id(kind: str, *parts: Any) -> str:
    natural_key = "|".join(norm(part) for part in parts)
    return str(uuid.uuid5(NAMESPACE, f"{kind}|{natural_key}"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_names(value: Any) -> list[str]:
    return [name for raw in clean(value).split("<|>") if (name := clean(raw))]


def normalized_alias_rows(
    mapping: pd.DataFrame, water: pd.DataFrame
) -> pd.DataFrame:
    """Return the source-normalized alias/CSD/DOI relation rows."""

    rows: list[dict[str, str]] = []
    for frame, refcode_field, alias_field, doi_field in (
        (mapping, "Ref Code", "MOF Name", "Reference"),
        (water, "Ref Code", "MOF Name", "Reference"),
    ):
        for _, row in frame.iterrows():
            refcode = canonical_refcode(row[refcode_field])
            doi = clean(row[doi_field])
            for alias in split_names(row[alias_field]):
                rows.append({"refcode": refcode, "alias": alias, "doi": doi})
    return (
        pd.DataFrame(rows)
        .drop_duplicates(["refcode", "alias", "doi"])
        .sort_values(["refcode", "alias", "doi"])
    )


def relation_type(description: str) -> str:
    match = re.match(r"\[([^]]+)]", description)
    return match.group(1) if match else "RELATED_TO"


class StableGraph:
    """Deterministic graph builder with natural-key deduplication."""

    def __init__(self) -> None:
        self.entities: dict[str, dict[str, Any]] = {}
        self.entity_descriptions: dict[str, list[str]] = defaultdict(list)
        self.relationships: dict[tuple[str, ...], dict[str, Any]] = {}
        self.title_lookup: dict[str, str] = {}

    def entity(self, title: str, entity_type: str, description: str) -> str:
        title_key = norm(title)
        canonical_title = self.title_lookup.get(title_key)
        if canonical_title is None:
            canonical_title = title
            self.title_lookup[title_key] = canonical_title
            self.entities[canonical_title] = {
                "id": stable_id("entity", canonical_title),
                "title": canonical_title,
                "type": entity_type,
            }
        if (
            description
            and clean(description) not in self.entity_descriptions[canonical_title]
        ):
            self.entity_descriptions[canonical_title].append(clean(description))
        return self.entities[canonical_title]["id"]

    def fact(
        self,
        source: str,
        target: str,
        kind: str,
        description: str,
        evidence: str,
        doi: str,
        weight: float = 1.0,
        source_row_hash: str = "",
    ) -> str:
        source = self.title_lookup.get(norm(source), source)
        target = self.title_lookup.get(norm(target), target)
        if source not in self.entities or target not in self.entities:
            raise ValueError(f"Missing endpoint: {source} -> {target}")
        key = (
            source,
            kind,
            target,
            norm(doi),
            norm(description),
            norm(source_row_hash),
        )
        if key in self.relationships:
            return self.relationships[key]["id"]
        rel_id = stable_id("relationship", *key)
        text_id = stable_id("text_unit", rel_id, evidence)
        self.relationships[key] = {
            "id": rel_id,
            "source": source,
            "target": target,
            "description": f"[{kind}] {clean(description)}",
            "weight": float(weight),
            "text_unit_id": text_id,
            "evidence": clean(evidence or description),
            "document_id": clean(doi),
        }
        return rel_id

    def frames(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        degree: dict[str, int] = defaultdict(int)
        entity_text: dict[str, set[str]] = defaultdict(set)
        ordered_relationships = sorted(
            self.relationships.values(), key=lambda row: row["id"]
        )
        for row in ordered_relationships:
            degree[row["source"]] += 1
            degree[row["target"]] += 1
            entity_text[row["source"]].add(row["text_unit_id"])
            entity_text[row["target"]].add(row["text_unit_id"])

        entity_rows: list[dict[str, Any]] = []
        for number, title in enumerate(sorted(self.entities)):
            entity = self.entities[title]
            # Rich literature evidence must lead the embedding input.  A plain
            # alphabetical join placed it after long computational profiles,
            # often beyond the 8k-character description cap.
            description_parts = sorted(
                self.entity_descriptions[title],
                key=lambda value: (0 if value.startswith("[D RICH DEMO]") else 1, value),
            )
            description = " ".join(description_parts)
            entity_rows.append(
                {
                    **entity,
                    "description": description[:8000],
                    "human_readable_id": number,
                    "text_unit_ids": sorted(entity_text[title]),
                    "frequency": len(entity_text[title]),
                    "degree": degree[title],
                }
            )

        relationship_rows: list[dict[str, Any]] = []
        text_rows: list[dict[str, Any]] = []
        entity_ids = {title: row["id"] for title, row in self.entities.items()}
        for number, row in enumerate(ordered_relationships):
            relationship_rows.append(
                {
                    "id": row["id"],
                    "source": row["source"],
                    "target": row["target"],
                    "description": row["description"],
                    "weight": row["weight"],
                    "text_unit_ids": [row["text_unit_id"]],
                    "human_readable_id": number,
                    "combined_degree": degree[row["source"]] + degree[row["target"]],
                }
            )
            text_rows.append(
                {
                    "id": row["text_unit_id"],
                    "text": row["evidence"][:5000],
                    "n_tokens": max(1, len(row["evidence"].split())),
                    "document_id": row["document_id"],
                    "entity_ids": [entity_ids[row["source"]], entity_ids[row["target"]]],
                    "relationship_ids": [row["id"]],
                    "covariate_ids": [],
                    "human_readable_id": number,
                }
            )

        return (
            pd.DataFrame(entity_rows),
            pd.DataFrame(relationship_rows),
            pd.DataFrame(text_rows),
        )


def add_mapping_sources(graph: StableGraph, mapping: pd.DataFrame) -> None:
    for _, row in mapping.iterrows():
        original_refcode = clean(row["Ref Code"]).upper()
        refcode = canonical_refcode(original_refcode)
        doi = clean(row["Reference"])
        names = split_names(row["MOF Name"])
        if not refcode:
            continue
        mof = f"MOF::{refcode}"
        graph.entity(
            mof,
            "MOF",
            f"[A IDENTITY] Canonical CSD MOF {refcode}. Published names/coreferences: "
            f"{'; '.join(names) or 'not reported'}. Reference DOI: {doi}."
            + (
                f" Published source code {original_refcode} was normalized to {refcode}."
                if original_refcode != refcode
                else ""
            ),
        )
        publication = f"PUBLICATION::{doi or 'UNRESOLVED-' + refcode}"
        graph.entity(publication, "PUBLICATION", f"Publication DOI: {doi or 'unresolved'}.")
        graph.fact(
            mof,
            publication,
            "REPORTED_IN",
            f"CSD MOF {refcode} is linked to publication DOI {doi}.",
            f"Published MOF-ChemUnity mapping row: {refcode}; DOI {doi}.",
            doi,
            source_row_hash=stable_id("reported-in", refcode, doi),
        )
        for alias in names:
            alias_title = f"ALIAS::{alias}::{refcode}"
            graph.entity(
                alias_title,
                "MOF_ALIAS",
                f"Scoped name/coreference '{alias}' for CSD MOF {refcode}; DOI {doi}.",
            )
            graph.fact(
                alias_title,
                mof,
                "ALIAS_OF",
                f"'{alias}' is a published name/coreference of CSD refcode {refcode}. "
                f"Source DOI: {doi}.",
                f"Published MOF-ChemUnity mapping: {alias} -> {refcode}; DOI {doi}.",
                doi,
                weight=2.0,
            )


def add_water_sources(graph: StableGraph, water: pd.DataFrame) -> None:
    for _, row in water.iterrows():
        refcode = canonical_refcode(row["Ref Code"])
        doi = clean(row["Reference"])
        label = clean(row["Value"]).title()
        names = split_names(row["MOF Name"])
        summary = clean(row.get("Summary"))
        if not refcode or label not in {"Stable", "Unstable"}:
            continue
        mof = f"MOF::{refcode}"
        graph.entity(
            mof,
            "MOF",
            f"[A IDENTITY] Canonical CSD MOF {refcode}. "
            f"Water-stability source DOI: {doi}.",
        )
        publication = f"PUBLICATION::{doi or 'UNRESOLVED-' + refcode}"
        graph.entity(publication, "PUBLICATION", f"Publication DOI: {doi or 'unresolved'}.")
        graph.fact(
            mof,
            publication,
            "REPORTED_IN",
            f"CSD MOF {refcode} is linked to publication DOI {doi}.",
            f"Published MOF-ChemUnity water-stability row: {refcode}; DOI {doi}.",
            doi,
            source_row_hash=stable_id("reported-in", refcode, doi),
        )
        for alias in names:
            alias_title = f"ALIAS::{alias}::{refcode}"
            graph.entity(
                alias_title,
                "MOF_ALIAS",
                f"Scoped name/coreference '{alias}' for CSD MOF {refcode}; DOI {doi}.",
            )
            graph.fact(
                alias_title,
                mof,
                "ALIAS_OF",
                f"'{alias}' is a published name/coreference of CSD refcode {refcode}. "
                f"Source DOI: {doi}.",
                f"Published MOF-ChemUnity mapping: {alias} -> {refcode}; DOI {doi}.",
                doi,
                weight=2.0,
            )
        water_row_hash = stable_id("water-row", refcode, label, doi, summary, *names)
        observation = f"WATER_OBSERVATION::{water_row_hash}"
        graph.entity(
            observation,
            "FACT_OBSERVATION",
            f"Water Stability observation for {refcode}: {label}. DOI {doi}. "
            f"Evidence: {summary or 'not reported'}.",
        )
        graph.fact(
            mof,
            observation,
            "HAS_WATER_STABILITY_OBSERVATION",
            f"Water Stability = {label}. CSD refcode: {refcode}. Source DOI: {doi}.",
            f"{summary or f'Water Stability = {label}.'} [DOI: {doi}]",
            doi,
            weight=3.0,
            source_row_hash=water_row_hash,
        )


def profile_text(row: pd.Series, columns: list[str]) -> str:
    """Render non-empty source fields without changing their labels or values."""
    fields = []
    for column in columns:
        value = clean(row.get(column))
        if value:
            fields.append(f"{column} = {value}")
    return "; ".join(fields)


def add_computational_sources(
    graph: StableGraph, computational: pd.DataFrame
) -> None:
    """Attach every public computational field as one profile per CSD MOF."""
    columns = [column for column in computational.columns if column != "CSD code"]
    for _, row in computational.iterrows():
        refcode = canonical_refcode(row.get("CSD code"))
        if not refcode:
            continue
        doi = clean(row.get("DOI"))
        payload = profile_text(row, columns)
        mof = f"MOF::{refcode}"
        graph.entity(
            mof,
            "MOF",
            f"[B COMPUTATIONAL] Public computational profile for CSD MOF {refcode}: "
            f"{payload}.",
        )
        profile_hash = stable_id("computational-row", refcode, payload)
        profile = f"COMPUTATIONAL_PROFILE::{profile_hash}"
        graph.entity(
            profile,
            "COMPUTATIONAL_PROFILE",
            f"Computational profile for CSD MOF {refcode}: {payload}.",
        )
        description = (
            f"CSD MOF {refcode} has the following public computational profile: "
            f"{payload}."
        )
        graph.fact(
            mof,
            profile,
            "HAS_COMPUTATIONAL_PROFILE",
            description,
            f"{description}{f' [DOI: {doi}]' if doi else ''}",
            doi,
            weight=2.0,
            source_row_hash=profile_hash,
        )
        if doi:
            publication = f"PUBLICATION::{doi}"
            graph.entity(publication, "PUBLICATION", f"Publication DOI: {doi}.")
            graph.fact(
                mof,
                publication,
                "REPORTED_IN",
                f"CSD MOF {refcode} is linked to publication DOI {doi}.",
                f"MOF-ChemUnity computational row: {refcode}; DOI {doi}.",
                doi,
                source_row_hash=stable_id("reported-in", refcode, doi),
            )


def add_descriptor_sources(graph: StableGraph, descriptors: pd.DataFrame) -> None:
    """Keep all descriptors in Parquet and expose readable geometry in the graph."""
    available = [
        column for column in DESCRIPTOR_GRAPH_FIELDS if column in descriptors.columns
    ]
    for _, row in descriptors.iterrows():
        refcode = canonical_refcode(row.get("name"))
        if not refcode:
            continue
        payload = profile_text(row, available)
        if not payload:
            continue
        mof = f"MOF::{refcode}"
        graph.entity(
            mof,
            "MOF",
            f"[C DESCRIPTORS] Public geometric descriptors for CSD MOF {refcode}: "
            f"{payload}.",
        )
        profile_hash = stable_id("descriptor-row", refcode, payload)
        profile = f"DESCRIPTOR_PROFILE::{profile_hash}"
        graph.entity(
            profile,
            "DESCRIPTOR_PROFILE",
            f"Geometric descriptor profile for CSD MOF {refcode}: {payload}.",
        )
        description = (
            f"CSD MOF {refcode} has these public geometric descriptors: {payload}."
        )
        graph.fact(
            mof,
            profile,
            "HAS_DESCRIPTOR_PROFILE",
            description,
            description,
            "",
            source_row_hash=profile_hash,
        )


def add_demo_sources(graph: StableGraph, demo: list[dict[str, Any]]) -> None:
    """Add rich facts available only for the public 100-record demo."""
    for record in demo:
        refcode = canonical_refcode(record.get("refcode"))
        if not refcode:
            continue
        mof = f"MOF::{refcode}"
        dois = [clean(value) for value in record.get("references", []) if clean(value)]
        default_doi = dois[0] if dois else ""
        # Local GraphRAG maps a semantic query to entity-description vectors
        # before it can follow relationships to text units.  Preserve concise
        # literature evidence on the MOF description as well as in text_units;
        # otherwise paraphrased evidence questions cannot reach the correct
        # MOF even though their answer is present in the index.
        semantic_fragments: list[str] = []
        for item in record.get("experimental_properties", []):
            if not isinstance(item, dict) or not clean(item.get("name")):
                continue
            evidence = clean(item.get("justification")) or clean(item.get("summary"))
            if evidence:
                semantic_fragments.append(
                    f"{clean(item.get('name'))} evidence: {evidence[:500]}"
                )
        for item in record.get("applications", []):
            if not isinstance(item, dict) or not clean(item.get("name")):
                continue
            evidence = clean(item.get("justification"))
            if evidence:
                semantic_fragments.append(
                    f"{clean(item.get('name'))} ({clean(item.get('recommendation'))}): "
                    f"{evidence[:500]}"
                )
        synthesis = record.get("synthesis")
        if isinstance(synthesis, dict) and clean(synthesis.get("procedure")):
            semantic_fragments.append(
                f"Synthesis procedure: {clean(synthesis.get('procedure'))[:1000]}"
            )
        semantic_summary = " ".join(semantic_fragments)[:6000]
        graph.entity(
            mof,
            "MOF",
            f"[D RICH DEMO] Rich public-demo record for CSD MOF {refcode}. "
            f"Literature evidence: {semantic_summary or 'not provided'}",
        )

        for item in record.get("experimental_properties", []):
            if not isinstance(item, dict) or not clean(item.get("name")):
                continue
            name = clean(item["name"])
            value = clean(item.get("value"))
            unit = clean(item.get("units"))
            condition = clean(item.get("condition"))
            doi = clean(item.get("reference")) or default_doi
            observation = "EXPERIMENTAL_OBSERVATION::" + stable_id(
                "demo-experimental", refcode, name, value, unit, condition, doi
            )
            graph.entity(
                observation,
                "FACT_OBSERVATION",
                f"Experimental property observation for {refcode}: {name} = {value} {unit}."
            )
            description = f"{name} = {value}{(' ' + unit) if unit else ''}."
            if condition:
                description += f" Condition: {condition}."
            description += f" CSD refcode: {refcode}. Source DOI: {doi}."
            evidence = clean(item.get("justification")) or clean(item.get("summary")) or description
            graph.fact(
                mof,
                observation,
                "HAS_EXPERIMENTAL_PROPERTY",
                description,
                f"{evidence} [DOI: {doi}]",
                doi,
                weight=2.0,
            )

        for item in record.get("computational_properties", []):
            if not isinstance(item, dict) or not clean(item.get("name")):
                continue
            name = clean(item["name"])
            value = clean(item.get("value"))
            observation = "COMPUTED_OBSERVATION::" + stable_id(
                "demo-computed", refcode, name, value, default_doi
            )
            graph.entity(
                observation,
                "FACT_OBSERVATION",
                f"Computed property observation for {refcode}: {name} = {value}."
            )
            description = (
                f"{name} = {value}. CSD refcode: {refcode}. Source DOI: {default_doi}."
            )
            graph.fact(
                mof,
                observation,
                "HAS_COMPUTED_PROPERTY",
                description,
                description,
                default_doi,
            )

        for item in record.get("applications", []):
            if not isinstance(item, dict) or not clean(item.get("name")):
                continue
            name = clean(item["name"])
            status = clean(item.get("recommendation")) or "Mentioned"
            doi = clean(item.get("reference")) or default_doi
            observation = "APPLICATION_OBSERVATION::" + stable_id(
                "demo-application", refcode, name, status, doi
            )
            graph.entity(
                observation,
                "FACT_OBSERVATION",
                f"Application observation for {refcode}: {name}, status {status}."
            )
            description = (
                f"CSD MOF {refcode} is linked to application '{name}' with status "
                f"'{status}'. Source DOI: {doi}."
            )
            graph.fact(
                mof,
                observation,
                "HAS_APPLICATION",
                description,
                f"{clean(item.get('justification')) or description} [DOI: {doi}]",
                doi,
                weight=2.0,
            )

        synthesis = record.get("synthesis")
        if isinstance(synthesis, dict) and any(clean(value) for value in synthesis.values()):
            doi = clean(synthesis.get("reference")) or default_doi
            fields = []
            for label, key in (
                ("metal precursor", "metal_precursor"),
                ("linker", "linker"),
                ("solvent", "solvent"),
                ("temperature", "temperature"),
                ("reaction time", "reaction_time"),
            ):
                if value := clean(synthesis.get(key)):
                    fields.append(f"{label}: {value}")
            observation = "SYNTHESIS_OBSERVATION::" + stable_id(
                "demo-synthesis", refcode, doi, *fields
            )
            graph.entity(
                observation,
                "FACT_OBSERVATION",
                f"Synthesis observation for {refcode}: {'; '.join(fields)}."
            )
            description = (
                f"Synthesis of {refcode}: {'; '.join(fields)}. Source DOI: {doi}."
            )
            graph.fact(
                mof,
                observation,
                "HAS_SYNTHESIS",
                description,
                f"{clean(synthesis.get('procedure')) or description} [DOI: {doi}]",
                doi,
            )


def bucket_for_refcode(refcode: str, buckets: int) -> int:
    return int(hashlib.sha256(refcode.encode("utf-8")).hexdigest()[:8], 16) % buckets


def format_number(value: Any) -> str:
    return format(float(value), ".12g")


def aggregate_lines(
    frame: pd.DataFrame,
    refcode_column: str,
    fields: list[str],
    bucket: int,
    buckets: int,
    prefix: str,
) -> list[str]:
    if frame.empty:
        return []
    scoped = frame[
        frame[refcode_column].map(
            lambda value: bucket_for_refcode(canonical_refcode(value), buckets) == bucket
        )
    ]
    lines = []
    for field in fields:
        if field not in scoped.columns:
            continue
        numeric = pd.to_numeric(scoped[field], errors="coerce")
        valid = scoped.loc[numeric.notna(), [refcode_column]].copy()
        if valid.empty:
            continue
        valid["value"] = numeric[numeric.notna()].astype(float)
        valid["refcode"] = valid[refcode_column].map(canonical_refcode)
        valid = valid.sort_values(["value", "refcode"])
        minimum_value = valid.iloc[0]["value"]
        maximum_value = valid.iloc[-1]["value"]
        minimum_rows = valid[valid["value"].eq(minimum_value)]
        maximum_rows = valid[valid["value"].eq(maximum_value)]
        minimum_refcodes = sorted(minimum_rows["refcode"].unique().tolist())
        maximum_refcodes = sorted(maximum_rows["refcode"].unique().tolist())
        lines.append(
            f"{prefix}_AGGREGATE | field={field} | count={len(valid)} | "
            f"sum={format_number(valid['value'].sum())} | "
            f"min={format_number(minimum_value)} | "
            f"min_refcodes={json.dumps(minimum_refcodes, separators=(',', ':'))} | "
            f"max={format_number(maximum_value)} | "
            f"max_refcodes={json.dumps(maximum_refcodes, separators=(',', ':'))}"
        )
    return lines


def categorical_count_lines(
    scoped: pd.DataFrame,
    field: str,
    values: list[str],
) -> list[str]:
    """Emit partition-local counts for globally common categorical values."""

    if field not in scoped.columns:
        return []
    counts = scoped[field].map(clean).value_counts()
    return [
        "CATEGORICAL_COUNT | "
        f"field={field} | value={json.dumps(value, ensure_ascii=False)} | "
        f"count={int(counts.get(value, 0))}"
        for value in values
    ]


def grouped_numeric_lines(
    scoped: pd.DataFrame,
    *,
    group_field: str,
    group_values: list[str],
    numeric_fields: list[str],
    refcode_column: str,
) -> list[str]:
    """Emit mergeable group statistics without embedding benchmark answers."""

    if group_field not in scoped.columns:
        return []
    lines: list[str] = []
    cleaned_groups = scoped[group_field].map(clean)
    for group_value in group_values:
        group = scoped[cleaned_groups.eq(group_value)]
        for field in numeric_fields:
            if field not in group.columns:
                continue
            numeric = pd.to_numeric(group[field], errors="coerce")
            valid = group.loc[numeric.notna(), [refcode_column]].copy()
            if valid.empty:
                continue
            valid["value"] = numeric[numeric.notna()].astype(float)
            valid["refcode"] = valid[refcode_column].map(canonical_refcode)
            if "DOI" in group.columns:
                valid["doi"] = group.loc[numeric.notna(), "DOI"].map(clean)
            else:
                valid["doi"] = ""
            maximum_value = valid["value"].max()
            maximum_rows = valid[valid["value"].eq(maximum_value)]
            maximum_refcodes = sorted(maximum_rows["refcode"].unique().tolist())
            maximum_dois = sorted(
                value for value in maximum_rows["doi"].unique().tolist() if value
            )
            lines.append(
                "GROUP_NUMERIC_AGGREGATE | "
                f"group_field={group_field} | "
                f"group_value={json.dumps(group_value, ensure_ascii=False)} | "
                f"field={field} | count={len(valid)} | "
                f"sum={format_number(valid['value'].sum())} | "
                f"max={format_number(maximum_value)} | "
                f"max_refcodes={json.dumps(maximum_refcodes, separators=(',', ':'))} | "
                f"max_dois={json.dumps(maximum_dois, separators=(',', ':'))}"
            )
    return lines


def pair_aggregate_lines(
    scoped: pd.DataFrame,
    fields: list[str],
) -> list[str]:
    """Emit sufficient statistics for corpus-level Pearson correlations."""

    available = [field for field in fields if field in scoped.columns]
    lines: list[str] = []
    for field_x, field_y in itertools.combinations(available, 2):
        pair = pd.DataFrame(
            {
                "x": pd.to_numeric(scoped[field_x], errors="coerce"),
                "y": pd.to_numeric(scoped[field_y], errors="coerce"),
            }
        ).dropna()
        if pair.empty:
            continue
        lines.append(
            "PAIR_NUMERIC_AGGREGATE | "
            f"field_x={field_x} | field_y={field_y} | count={len(pair)} | "
            f"sum_x={format_number(pair['x'].sum())} | "
            f"sum_y={format_number(pair['y'].sum())} | "
            f"sum_x2={format_number((pair['x'] * pair['x']).sum())} | "
            f"sum_y2={format_number((pair['y'] * pair['y']).sum())} | "
            f"sum_xy={format_number((pair['x'] * pair['y']).sum())}"
        )
    return lines


def build_communities(
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    text_units: pd.DataFrame,
    computational: pd.DataFrame,
    descriptors: pd.DataFrame,
    buckets: int,
    aliases: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    entity_id = dict(zip(entities["title"], entities["id"], strict=True))
    text_by_relationship = dict(
        zip(relationships["id"], relationships["text_unit_ids"], strict=True)
    )

    def relationship_bucket(row: Any) -> int:
        titles = (clean(row.source), clean(row.target))
        for title in titles:
            if title.startswith("MOF::"):
                return bucket_for_refcode(title.removeprefix("MOF::"), buckets)
        for title in titles:
            if title.startswith("ALIAS::"):
                return bucket_for_refcode(title.rsplit("::", 1)[-1], buckets)
        return 0

    scoped: dict[int, list[Any]] = defaultdict(list)
    for row in relationships.itertuples(index=False):
        scoped[relationship_bucket(row)].append(row)

    computational_groups = computational.copy()
    computational_groups["_bucket"] = computational_groups["CSD code"].map(
        lambda value: bucket_for_refcode(canonical_refcode(value), buckets)
    )
    top_metal_values = (
        computational["Metal types"].map(clean).replace("", pd.NA).dropna()
        .value_counts().head(20).index.tolist()
    )
    crystal_values = sorted(
        value
        for value in computational["Crystal system"].map(clean).unique().tolist()
        if value
    )
    top_journal_values = (
        computational["Journal"].map(clean).replace("", pd.NA).dropna()
        .value_counts().head(20).index.tolist()
    )
    publication_titles = {
        clean(value).removeprefix("PUBLICATION::")
        for value in entities.loc[
            entities["title"].str.startswith("PUBLICATION::"), "title"
        ]
    }
    rich_demo_refcodes = {
        clean(row.source).removeprefix("MOF::")
        for row in relationships.itertuples(index=False)
        if clean(row.source).startswith("MOF::")
        and clean(row.target).startswith(
            (
                "EXPERIMENTAL_OBSERVATION::",
                "APPLICATION_OBSERVATION::",
                "SYNTHESIS_OBSERVATION::",
            )
        )
    }

    community_rows: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    period = date.today().isoformat()
    for bucket in range(buckets):
        rows = scoped[bucket]
        endpoint_titles = sorted({title for row in rows for title in (row.source, row.target)})
        rel_ids = sorted(row.id for row in rows)
        text_ids = sorted(
            {text_id for rel_id in rel_ids for text_id in text_by_relationship[rel_id]}
        )
        mof_count = len({
            title for title in endpoint_titles if title.startswith("MOF::")
        })
        alias_count = (
            int(
                aliases["refcode"].map(
                    lambda value: bucket_for_refcode(canonical_refcode(value), buckets)
                ).eq(bucket).sum()
            )
            if aliases is not None
            else sum(relation_type(row.description) == "ALIAS_OF" for row in rows)
        )
        computational_count = sum(
            relation_type(row.description) == "HAS_COMPUTATIONAL_PROFILE"
            for row in rows
        )
        descriptor_count = sum(
            relation_type(row.description) == "HAS_DESCRIPTOR_PROFILE" for row in rows
        )
        stable = sum(
            relation_type(row.description) == "HAS_WATER_STABILITY_OBSERVATION"
            and "Water Stability = Stable" in row.description
            for row in rows
        )
        unstable = sum(
            relation_type(row.description) == "HAS_WATER_STABILITY_OBSERVATION"
            and "Water Stability = Unstable" in row.description
            for row in rows
        )
        publication_count = sum(
            bucket_for_refcode(value, buckets) == bucket
            for value in publication_titles
        )
        rich_demo_count = sum(
            bucket_for_refcode(value, buckets) == bucket
            for value in rich_demo_refcodes
        )
        computational_scoped = computational_groups[
            computational_groups["_bucket"].eq(bucket)
        ]
        community_id = stable_id("community", bucket, buckets)
        community_rows.append(
            {
                "id": community_id,
                "human_readable_id": bucket,
                "community": bucket,
                "level": 0,
                "parent": -1,
                "children": [],
                "title": f"Expanded open-data partition {bucket:02d}",
                "entity_ids": [entity_id[title] for title in endpoint_titles],
                "relationship_ids": rel_ids,
                "text_unit_ids": text_ids,
                "period": period,
                "size": len(endpoint_titles),
            }
        )
        findings = [
            {"summary": "Partition MOF coverage", "explanation": f"{mof_count} canonical CSD MOFs."},
            {"summary": "Partition alias coverage", "explanation": f"{alias_count} scoped alias-to-CSD relationships."},
            {"summary": "Partition water stability", "explanation": f"Stable={stable}; Unstable={unstable}."},
            {"summary": "Partition computational coverage", "explanation": f"{computational_count} computational profiles."},
            {"summary": "Partition descriptor coverage", "explanation": f"{descriptor_count} geometric descriptor profiles."},
        ]
        numeric_lines = aggregate_lines(
            computational,
            "CSD code",
            GLOBAL_AGGREGATE_FIELDS,
            bucket,
            buckets,
            "COMPUTATIONAL",
        )
        descriptor_lines = aggregate_lines(
            descriptors,
            "name",
            [
                "Largest_included_sphere",
                "Largest_free_sphere",
                "ASA_m^2/g",
                "Density",
            ],
            bucket,
            buckets,
            "DESCRIPTOR",
        )
        categorical_lines = (
            categorical_count_lines(
                computational_scoped, "Metal types", top_metal_values
            )
            + categorical_count_lines(
                computational_scoped, "Crystal system", crystal_values
            )
            + categorical_count_lines(
                computational_scoped, "Journal", top_journal_values
            )
        )
        grouped_lines = grouped_numeric_lines(
            computational_scoped,
            group_field="Metal types",
            group_values=top_metal_values,
            numeric_fields=GLOBAL_AGGREGATE_FIELDS,
            refcode_column="CSD code",
        ) + grouped_numeric_lines(
            computational_scoped,
            group_field="Crystal system",
            group_values=crystal_values,
            numeric_fields=["density [g/cm^3]"],
            refcode_column="CSD code",
        )
        pair_lines = pair_aggregate_lines(
            computational_scoped, GLOBAL_AGGREGATE_FIELDS
        )
        content = (
            f"# Expanded MOF-ChemUnity partition {bucket:02d}\n\n"
            f"This is one of {buckets} deterministic partitions of the full public-data graph. "
            "Counts below are partition-local and must be summed across all partitions for corpus totals.\n\n"
            f"PARTITION_MOF_COUNT: {mof_count}\n\n"
            f"PARTITION_ALIAS_RELATIONSHIP_COUNT: {alias_count}\n\n"
            f"PARTITION_WATER_STABILITY: Stable={stable}; Unstable={unstable}\n\n"
            f"PARTITION_COMPUTATIONAL_PROFILE_COUNT: {computational_count}\n\n"
            f"PARTITION_DESCRIPTOR_PROFILE_COUNT: {descriptor_count}\n\n"
            f"PARTITION_PUBLICATION_COUNT: {publication_count}\n\n"
            f"PARTITION_RICH_DEMO_COUNT: {rich_demo_count}\n\n"
            "Generic numeric summaries (schema-derived, not benchmark-specific):\n"
            + "\n".join(numeric_lines + descriptor_lines)
            + "\n\nGeneric categorical counts for globally common values:\n"
            + "\n".join(categorical_lines)
            + "\n\nGeneric mergeable grouped numeric summaries:\n"
            + "\n".join(grouped_lines)
            + "\n\nGeneric pairwise numeric sufficient statistics:\n"
            + "\n".join(pair_lines)
            + "\n"
        )
        report_json = {
            "title": f"Expanded open-data partition {bucket:02d}",
            "summary": "Deterministic, leakage-free public-data partition statistics.",
            "findings": findings,
            "rating": 7.0,
            "rating_explanation": "High coverage value for MOF identity and water-stability queries.",
        }
        report_rows.append(
            {
                "id": stable_id("community-report", bucket, buckets),
                "human_readable_id": bucket,
                "community": bucket,
                "level": 0,
                "parent": -1,
                "children": [],
                "title": report_json["title"],
                "summary": report_json["summary"],
                "full_content": content,
                "rank": 7.0,
                "rating_explanation": report_json["rating_explanation"],
                "findings": findings,
                "full_content_json": json.dumps(report_json, ensure_ascii=False),
                "period": period,
                "size": len(endpoint_titles),
            }
        )
    return pd.DataFrame(community_rows), pd.DataFrame(report_rows)


def deterministic_refcode_subset(
    refcodes: set[str], scale: int | None
) -> set[str]:
    cleaned = {canonical_refcode(value) for value in refcodes if canonical_refcode(value)}
    if scale is None or scale >= len(cleaned):
        return cleaned
    ranked = sorted(
        cleaned,
        key=lambda value: (hashlib.sha256(value.encode("utf-8")).hexdigest(), value),
    )
    return set(ranked[:scale])


def write_normalized_tables(
    output: Path,
    mapping: pd.DataFrame,
    water: pd.DataFrame,
    computational: pd.DataFrame,
    descriptors: pd.DataFrame,
    demo: list[dict[str, Any]],
) -> dict[str, int]:
    mapping_refs = {canonical_refcode(value) for value in mapping["Ref Code"]}
    water_refs = {canonical_refcode(value) for value in water["Ref Code"]}
    computational_refs = {
        canonical_refcode(value) for value in computational["CSD code"]
    }
    descriptor_refs = {canonical_refcode(value) for value in descriptors["name"]}
    demo_refs = {
        canonical_refcode(record.get("refcode")) for record in demo
        if canonical_refcode(record.get("refcode"))
    }
    all_refs = sorted(
        mapping_refs | water_refs | computational_refs | descriptor_refs | demo_refs
    )

    doi_by_refcode: dict[str, set[str]] = defaultdict(set)
    for _, row in mapping.iterrows():
        if doi := clean(row["Reference"]):
            doi_by_refcode[canonical_refcode(row["Ref Code"])].add(doi)
    for _, row in water.iterrows():
        if doi := clean(row["Reference"]):
            doi_by_refcode[canonical_refcode(row["Ref Code"])].add(doi)
    for _, row in computational.iterrows():
        if doi := clean(row.get("DOI")):
            doi_by_refcode[canonical_refcode(row["CSD code"])].add(doi)

    mofs = pd.DataFrame(
        [
            {
                "refcode": refcode,
                "primary_doi": sorted(doi_by_refcode[refcode])[0]
                if doi_by_refcode[refcode]
                else "",
                "dois": sorted(doi_by_refcode[refcode]),
                "has_literature_mapping": refcode in mapping_refs,
                "has_water_observation": refcode in water_refs,
                "has_computational_profile": refcode in computational_refs,
                "has_descriptor_profile": refcode in descriptor_refs,
                "has_rich_demo_record": refcode in demo_refs,
            }
            for refcode in all_refs
        ]
    )

    mapping_out = mapping.rename(
        columns={"Ref Code": "original_refcode", "MOF Name": "mof_name", "Reference": "doi"}
    )[["original_refcode", "mof_name", "doi"]].copy()
    mapping_out.insert(
        1, "refcode", mapping_out["original_refcode"].map(canonical_refcode)
    )
    mapping_out["correction_applied"] = (
        mapping_out["original_refcode"].map(lambda value: clean(value).upper())
        != mapping_out["refcode"]
    )
    for column in ("original_refcode", "mof_name", "doi"):
        mapping_out[column] = mapping_out[column].map(clean)
    mapping_out = mapping_out.sort_values(["refcode", "doi", "mof_name"])

    alias_rows = []
    for _, row in mapping.iterrows():
        original_refcode = clean(row["Ref Code"]).upper()
        refcode = canonical_refcode(original_refcode)
        doi = clean(row["Reference"])
        names = split_names(row["MOF Name"])
        for alias in names:
            alias_rows.append({
                "refcode": refcode,
                "alias": alias,
                "doi": doi,
                "source_row_hash": stable_id(
                    "mapping-row", original_refcode, refcode, doi, *names
                ),
            })
    for _, row in water.iterrows():
        refcode = canonical_refcode(row["Ref Code"])
        doi = clean(row["Reference"])
        for alias in split_names(row["MOF Name"]):
            alias_rows.append({
                "refcode": refcode,
                "alias": alias,
                "doi": doi,
                "source_row_hash": stable_id("water-alias-row", refcode, alias, doi),
            })
    aliases = pd.DataFrame(alias_rows).drop_duplicates(["refcode", "alias", "doi"])
    aliases = aliases.sort_values(["refcode", "alias", "doi"])

    publications = pd.concat(
        [
            mapping[["Reference"]].rename(columns={"Reference": "doi"}),
            water[["Reference"]].rename(columns={"Reference": "doi"}),
            computational[["DOI"]].rename(columns={"DOI": "doi"}),
        ],
        ignore_index=True,
    )
    publications["doi"] = publications["doi"].map(clean)
    publications = publications[publications["doi"].ne("")].drop_duplicates().sort_values("doi")

    water_out = water.rename(
        columns={
            "Ref Code": "refcode",
            "MOF Name": "mof_name",
            "Value": "label",
            "Summary": "evidence",
            "Reference": "doi",
        }
    )[["refcode", "mof_name", "label", "evidence", "doi"]].copy()
    water_out["refcode"] = water_out["refcode"].map(canonical_refcode)
    for column in ("mof_name", "label", "evidence", "doi"):
        water_out[column] = water_out[column].map(clean)
    water_out = water_out.sort_values(["refcode", "doi", "label", "evidence"])

    computational_out = computational.copy()
    computational_out.insert(
        0, "refcode", computational_out["CSD code"].map(canonical_refcode)
    )
    computational_out = computational_out.drop(columns=["CSD code"]).sort_values("refcode")

    descriptors_out = descriptors.copy()
    descriptors_out.insert(0, "refcode", descriptors_out["name"].map(canonical_refcode))
    descriptors_out = descriptors_out.drop(columns=["name"]).sort_values("refcode")

    normalized = output / "normalized"
    normalized.mkdir(parents=True, exist_ok=True)
    mofs.to_parquet(normalized / "mofs.parquet", index=False)
    mapping_out.to_parquet(normalized / "mapping.parquet", index=False)
    aliases.to_parquet(normalized / "aliases.parquet", index=False)
    publications.to_parquet(normalized / "publications.parquet", index=False)
    water_out.to_parquet(normalized / "water_facts.parquet", index=False)
    computational_out.to_parquet(
        normalized / "computational_properties.parquet", index=False
    )
    descriptors_out.to_parquet(normalized / "descriptors.parquet", index=False)
    return {
        "normalized_mofs": len(mofs),
        "normalized_mapping_rows": len(mapping_out),
        "normalized_aliases": len(aliases),
        "normalized_publications": len(publications),
        "normalized_water_facts": len(water_out),
        "normalized_computational_profiles": len(computational_out),
        "normalized_descriptor_profiles": len(descriptors_out),
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    mapping = pd.read_csv(args.mapping).fillna("")
    water = pd.read_csv(args.water).fillna("")
    computational = pd.read_csv(args.computational, low_memory=False)
    descriptors = pd.read_csv(args.descriptors, low_memory=False)
    demo = json.loads(args.demo.read_text(encoding="utf-8"))

    all_refcodes = {
        canonical_refcode(value) for value in mapping["Ref Code"]
    } | {
        canonical_refcode(value) for value in water["Ref Code"]
    } | {
        canonical_refcode(value) for value in computational["CSD code"]
    } | {
        canonical_refcode(value) for value in descriptors["name"]
    }
    allowed_refcodes = deterministic_refcode_subset(all_refcodes, args.scale)
    if args.scale is not None:
        mapping = mapping[
            mapping["Ref Code"].map(canonical_refcode).isin(allowed_refcodes)
        ].copy()
        water = water[
            water["Ref Code"].map(canonical_refcode).isin(allowed_refcodes)
        ].copy()
        computational = computational[
            computational["CSD code"].map(canonical_refcode).isin(allowed_refcodes)
        ].copy()
        descriptors = descriptors[
            descriptors["name"].map(canonical_refcode).isin(allowed_refcodes)
        ].copy()
        demo = [
            record
            for record in demo
            if canonical_refcode(record.get("refcode")) in allowed_refcodes
        ]

    graph = StableGraph()
    add_mapping_sources(graph, mapping)
    add_water_sources(graph, water)
    add_computational_sources(graph, computational)
    add_descriptor_sources(graph, descriptors)
    add_demo_sources(graph, demo)
    entities, relationships, text_units = graph.frames()
    communities, reports = build_communities(
        entities,
        relationships,
        text_units,
        computational,
        descriptors,
        args.partitions,
        normalized_alias_rows(mapping, water),
    )

    target = args.output
    temp = target.with_name(target.name + ".building")
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    normalized_stats = write_normalized_tables(
        temp, mapping, water, computational, descriptors, demo
    )
    for name, frame in (
        ("entities", entities),
        ("relationships", relationships),
        ("text_units", text_units),
        ("communities", communities),
        ("community_reports", reports),
    ):
        frame.to_parquet(temp / f"{name}.parquet", index=False)

    refcodes = {
        canonical_refcode(value) for value in mapping["Ref Code"]
    } | {
        canonical_refcode(value) for value in water["Ref Code"]
    } | {
        canonical_refcode(value) for value in computational["CSD code"]
    } | {
        canonical_refcode(value) for value in descriptors["name"]
    }
    mapping_dois = {clean(value) for value in mapping["Reference"] if clean(value)}
    computational_dois = {
        clean(value) for value in computational["DOI"] if clean(value)
    }
    configuration_root = args.output.parent
    configuration_files = [configuration_root / "settings.yaml"] + sorted(
        (configuration_root / "prompts").glob("*.txt")
    )
    stats: dict[str, Any] = {
        "build_schema_version": 4,
        "source_release": SOURCE_RELEASE,
        "scale_requested": args.scale or "full",
        "partitions": args.partitions,
        "canonical_csd_refcodes": len(refcodes),
        "mapping_rows": len(mapping),
        "mapping_dois": len(mapping_dois),
        "mapping_refcode_corrections_applied": int(
            mapping["Ref Code"].map(lambda value: clean(value).upper())
            .ne(mapping["Ref Code"].map(canonical_refcode))
            .sum()
        ),
        "refcode_corrections": REFCODE_CORRECTIONS,
        "alias_mentions": sum(len(split_names(value)) for value in mapping["MOF Name"]),
        "water_records": len(water),
        "water_stable": int((water["Value"] == "Stable").sum()),
        "water_unstable": int((water["Value"] == "Unstable").sum()),
        "computational_profiles": len(computational),
        "computational_fields_total": max(0, len(computational.columns) - 1),
        "computational_dois": len(computational_dois),
        "descriptor_profiles": len(descriptors),
        "descriptor_fields_total": max(0, len(descriptors.columns) - 1),
        "descriptor_fields_in_graph": len(DESCRIPTOR_GRAPH_FIELDS),
        "rich_demo_records": len(demo),
        "unpublished_full_experimental_dataset_included": False,
        "entities": len(entities),
        "relationships": len(relationships),
        "text_units": len(text_units),
        "community_reports": len(reports),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "pipeline_sha256": sha256(Path(__file__).resolve()),
        "configuration_sha256": {
            str(path.relative_to(configuration_root)).replace("\\", "/"): sha256(path)
            for path in configuration_files
            if path.exists()
        },
        "source_sha256": {
            "mapping": sha256(args.mapping),
            "water": sha256(args.water),
            "computational": sha256(args.computational),
            "descriptors": sha256(args.descriptors),
            "demo": sha256(args.demo),
        },
        **normalized_stats,
    }
    build_id_input = json.dumps(
        {key: value for key, value in stats.items() if key != "elapsed_seconds"},
        sort_keys=True,
    )
    stats["build_id"] = hashlib.sha256(build_id_input.encode()).hexdigest()[:16]
    (temp / "manifest.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if target.exists():
        backup = target.with_name(target.name + ".previous")
        if backup.exists():
            shutil.rmtree(backup)
        target.rename(backup)
        temp.rename(target)
        shutil.rmtree(backup)
    else:
        temp.rename(target)
    return stats


def refresh_reports_only(args: argparse.Namespace) -> dict[str, Any]:
    """Refresh derived community/report tables while preserving entity vectors."""

    output = args.output
    required = [output / f"{name}.parquet" for name in ("entities", "relationships", "text_units")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Cannot refresh reports; missing graph tables: {missing}")

    mapping = pd.read_csv(args.mapping).fillna("")
    water = pd.read_csv(args.water).fillna("")
    computational = pd.read_csv(args.computational, low_memory=False)
    descriptors = pd.read_csv(args.descriptors, low_memory=False)
    if args.scale is not None:
        refcodes = {
            canonical_refcode(value) for value in computational["CSD code"]
        } | {canonical_refcode(value) for value in descriptors["name"]}
        allowed = deterministic_refcode_subset(refcodes, args.scale)
        computational = computational[
            computational["CSD code"].map(canonical_refcode).isin(allowed)
        ].copy()
        descriptors = descriptors[
            descriptors["name"].map(canonical_refcode).isin(allowed)
        ].copy()

    communities, reports = build_communities(
        pd.read_parquet(output / "entities.parquet"),
        pd.read_parquet(output / "relationships.parquet"),
        pd.read_parquet(output / "text_units.parquet"),
        computational,
        descriptors,
        args.partitions,
        normalized_alias_rows(mapping, water),
    )
    for name, frame in (("communities", communities), ("community_reports", reports)):
        destination = output / f"{name}.parquet"
        temporary = output / f"{name}.parquet.building"
        frame.to_parquet(temporary, index=False)
        temporary.replace(destination)

    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report_path = output / "community_reports.parquet"
    manifest.update(
        {
            "report_schema_version": 2,
            "report_pipeline_sha256": sha256(Path(__file__).resolve()),
            "report_build_sha256": sha256(report_path),
            "community_reports": len(reports),
        }
    )
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "reports_only": True,
        "community_reports": len(reports),
        "report_build_sha256": manifest["report_build_sha256"],
        "entity_build_id_preserved": manifest.get("build_id"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    source = Path("data/mof_chemunity")
    parser.add_argument("--mapping", type=Path, default=source / "MOF_names_and_CSD_codes.csv")
    parser.add_argument("--water", type=Path, default=source / "water_stability_chemunity_v0.1.0.csv")
    parser.add_argument(
        "--computational",
        type=Path,
        default=source / "computational_properties.csv",
    )
    parser.add_argument(
        "--descriptors", type=Path, default=source / "descriptors.csv"
    )
    parser.add_argument("--demo", type=Path, default=source / "demo.json")
    parser.add_argument("--output", type=Path, default=Path("mof_graphrag_expanded/output"))
    parser.add_argument("--scale", type=int, help="Deterministic MOF subset size; omit for full open data")
    parser.add_argument("--partitions", type=int, default=16)
    parser.add_argument(
        "--reports-only",
        action="store_true",
        help="Refresh community/report summaries without replacing entities or LanceDB vectors.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    parsed_args = parse_args()
    result = refresh_reports_only(parsed_args) if parsed_args.reports_only else build(parsed_args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
