"""Integrity and provenance tests for the expanded MOF-ChemUnity snapshot.

These tests intentionally use the immutable public source files as the oracle.
They protect the scientific meaning of the data transformation: known CSD-code
typos are corrected with an audit trail, contradictory observations are kept,
IDs do not depend on row order, and corpus-level benchmark answers are never
inserted into GraphRAG community reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pytest

from expanded_pipeline import StableGraph, build, stable_id


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "mof_chemunity"

# Byte-level checksums of the files downloaded from the official MOF-ChemUnity
# GitHub release on 2026-08-14.  A changed byte must trigger a deliberate source
# review instead of silently changing the benchmark's ground truth.
OFFICIAL_SHA256 = {
    "mapping": "fd95f5de7c12500112e6b4022346b9d7ac582473a84d69387a427b56d77e4dd0",
    "water": "a01cfe309b454fc52aea2dc8afc371db9a5b0b58c5c2a9f0f6deab9b847e44c5",
    "demo": "a579c5a5e398630ab4d5d9beb50bf769dc78737ba1b2f0f1398c47fe039a7b09",
    "computational": "f218f1bfc6d0457e7237d9406cf744f96e914bbc2e59dcde53fdcee51182fcc0",
    "descriptors": "155e296015279ecc38951587c36553304b5227adce45ebcf7d52b3300435d8e8",
}

SOURCE_FILES = {
    "mapping": SOURCE / "MOF_names_and_CSD_codes.csv",
    "water": SOURCE / "water_stability_chemunity_v0.1.0.csv",
    "demo": SOURCE / "demo.json",
    "computational": SOURCE / "computational_properties.csv",
    "descriptors": SOURCE / "descriptors.csv",
}

# The official mapping CSV contains four truncated/transposed refcodes.  Each
# replacement is independently supported by an equal DOI in the official
# computational-properties table.
REFCODE_CORRECTIONS = {
    "EMUYA": "EMUYAM",
    "OWZEW01": "OWEZEW01",
    "IPWOA": "IPOWOA",
    "OPCUY": "OPUCUY",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _iter_ids(values: Iterable[Any]) -> Iterable[str]:
    """Flatten list-like Parquet cells without depending on their array type."""
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            yield value
            continue
        yield from (str(item) for item in value)


@pytest.fixture(scope="session")
def expanded_snapshot(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """Build the complete public snapshot once for all integration checks."""
    output = tmp_path_factory.mktemp("expanded-pipeline") / "output"
    args = argparse.Namespace(
        mapping=SOURCE_FILES["mapping"],
        water=SOURCE_FILES["water"],
        demo=SOURCE_FILES["demo"],
        computational=SOURCE_FILES["computational"],
        descriptors=SOURCE_FILES["descriptors"],
        output=output,
        scale=None,
        partitions=16,
    )
    stats = build(args)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert stats["build_id"] == manifest["build_id"]
    return output, manifest


def test_official_source_files_have_expected_checksums() -> None:
    assert set(SOURCE_FILES) == set(OFFICIAL_SHA256)
    for source_name, path in SOURCE_FILES.items():
        assert path.is_file(), f"Missing official source: {path}"
        assert _sha256(path) == OFFICIAL_SHA256[source_name]


def test_mapping_typo_corrections_are_supported_by_matching_dois() -> None:
    mapping = pd.read_csv(SOURCE_FILES["mapping"], dtype=str).fillna("")
    computational = pd.read_csv(
        SOURCE_FILES["computational"],
        usecols=["CSD code", "DOI"],
        dtype=str,
    ).fillna("")

    mapping_by_refcode = mapping.set_index("Ref Code")
    computational_by_refcode = computational.set_index("CSD code")
    assert set(REFCODE_CORRECTIONS).issubset(mapping_by_refcode.index)
    assert set(REFCODE_CORRECTIONS.values()).issubset(computational_by_refcode.index)
    for incorrect, corrected in REFCODE_CORRECTIONS.items():
        assert (
            mapping_by_refcode.at[incorrect, "Reference"].casefold()
            == computational_by_refcode.at[corrected, "DOI"].casefold()
        )


def test_mapping_typos_are_corrected_in_snapshot_and_audited(
    expanded_snapshot: tuple[Path, dict[str, Any]],
) -> None:
    output, manifest = expanded_snapshot
    mofs = pd.read_parquet(output / "normalized" / "mofs.parquet")
    entities = pd.read_parquet(output / "entities.parquet")
    refcodes = set(mofs["refcode"])
    titles = set(entities["title"])

    for incorrect, corrected in REFCODE_CORRECTIONS.items():
        assert incorrect not in refcodes
        assert f"MOF::{incorrect}" not in titles
        assert corrected in refcodes
        assert f"MOF::{corrected}" in titles

    # Corrections must be visible in provenance rather than being an undocumented
    # cleanup hidden inside the transformation code.
    assert manifest["refcode_corrections"] == REFCODE_CORRECTIONS


def test_all_open_structural_sources_are_normalized(
    expanded_snapshot: tuple[Path, dict[str, Any]],
) -> None:
    output, manifest = expanded_snapshot
    mofs = pd.read_parquet(output / "normalized" / "mofs.parquet")
    computational = pd.read_parquet(
        output / "normalized" / "computational_properties.parquet"
    )
    descriptors = pd.read_parquet(output / "normalized" / "descriptors.parquet")

    assert len(mofs) == mofs["refcode"].nunique() == 20_523
    assert len(computational) == computational["refcode"].nunique() == 20_523
    assert len(descriptors) == descriptors["refcode"].nunique() == 14_277
    assert set(descriptors["refcode"]).issubset(set(computational["refcode"]))
    assert manifest["canonical_csd_refcodes"] == 20_523


def test_beppap_conflicting_water_observations_are_both_preserved(
    expanded_snapshot: tuple[Path, dict[str, Any]],
) -> None:
    output, _ = expanded_snapshot
    water = pd.read_parquet(output / "normalized" / "water_facts.parquet")
    beppap = water[water["refcode"].eq("BEPPAP")]
    assert len(beppap) == 2
    assert set(beppap["label"]) == {"Stable", "Unstable"}
    assert beppap["evidence"].nunique() == 2

    relationships = pd.read_parquet(output / "relationships.parquet")
    beppap_facts = relationships[
        relationships["source"].eq("MOF::BEPPAP")
        & relationships["description"].str.startswith(
            "[HAS_WATER_STABILITY_OBSERVATION]"
        )
    ]
    assert len(beppap_facts) == 2
    assert any("Water Stability = Stable." in value for value in beppap_facts["description"])
    assert any("Water Stability = Unstable." in value for value in beppap_facts["description"])
    assert beppap_facts["target"].nunique() == 2


def test_graph_and_community_referential_integrity(
    expanded_snapshot: tuple[Path, dict[str, Any]],
) -> None:
    output, _ = expanded_snapshot
    entities = pd.read_parquet(output / "entities.parquet")
    relationships = pd.read_parquet(output / "relationships.parquet")
    text_units = pd.read_parquet(output / "text_units.parquet")
    communities = pd.read_parquet(output / "communities.parquet")

    assert entities["id"].is_unique and entities["title"].is_unique
    assert relationships["id"].is_unique
    assert text_units["id"].is_unique
    assert communities["id"].is_unique

    entity_titles = set(entities["title"])
    entity_ids = set(entities["id"])
    relationship_ids = set(relationships["id"])
    text_unit_ids = set(text_units["id"])
    assert set(relationships["source"]).issubset(entity_titles)
    assert set(relationships["target"]).issubset(entity_titles)
    assert set(_iter_ids(relationships["text_unit_ids"])).issubset(text_unit_ids)
    assert set(_iter_ids(text_units["entity_ids"])).issubset(entity_ids)
    assert set(_iter_ids(text_units["relationship_ids"])).issubset(relationship_ids)
    assert set(_iter_ids(communities["entity_ids"])).issubset(entity_ids)
    assert set(_iter_ids(communities["relationship_ids"])).issubset(relationship_ids)
    assert set(_iter_ids(communities["text_unit_ids"])).issubset(text_unit_ids)


def test_stable_graph_ids_and_frames_do_not_depend_on_input_order() -> None:
    facts = [
        ("MOF::BEPPAP", "PUBLICATION::10.1039/c3cc41842a", "REPORTED_IN"),
        ("ALIAS::ValZnCl::BEPPAP", "MOF::BEPPAP", "ALIAS_OF"),
    ]

    def make_graph(order: Iterable[tuple[str, str, str]]) -> tuple[pd.DataFrame, ...]:
        graph = StableGraph()
        def entity_type(title: str) -> str:
            if title.startswith("MOF::"):
                return "MOF"
            if title.startswith("PUBLICATION::"):
                return "PUBLICATION"
            return "MOF_ALIAS"

        for source, target, kind in order:
            graph.entity(source, entity_type(source), f"Description of {source}")
            graph.entity(target, entity_type(target), f"Description of {target}")
            graph.fact(
                source,
                target,
                kind,
                f"{source} {kind} {target}",
                f"Evidence for {source} {kind} {target}",
                "10.1039/c3cc41842a",
            )
        return graph.frames()

    forward = make_graph(facts)
    reverse = make_graph(reversed(facts))
    for forward_frame, reverse_frame in zip(forward, reverse, strict=True):
        pd.testing.assert_frame_equal(forward_frame, reverse_frame)

    assert stable_id("entity", "  MOF::BEPPAP  ") == stable_id("entity", "mof::beppap")
    assert stable_id("entity", "MOF::BEPPAP") == "c7b45abb-9dc5-5a32-8472-723f9d5f5512"


def test_case_only_alias_variants_cannot_create_uuid_collisions() -> None:
    graph = StableGraph()
    first = "ALIAS::compound 1::BEPPAP"
    second = "ALIAS::Compound 1::BEPPAP"
    first_id = graph.entity(first, "MOF_ALIAS", "First spelling")
    second_id = graph.entity(second, "MOF_ALIAS", "Second spelling")
    entities, _, _ = graph.frames()

    # stable_id deliberately case-folds natural keys, so the in-memory graph
    # must coalesce the two spellings instead of emitting duplicate UUID rows.
    assert first_id == second_id
    assert len(entities) == 1
    assert entities["id"].is_unique


def test_no_duplicate_edges_are_emitted(
    expanded_snapshot: tuple[Path, dict[str, Any]],
) -> None:
    output, _ = expanded_snapshot
    relationships = pd.read_parquet(output / "relationships.parquet")
    assert relationships["id"].is_unique
    duplicate = relationships.duplicated(
        subset=["source", "target", "description"], keep=False
    )
    assert not duplicate.any(), relationships.loc[
        duplicate, ["source", "target", "description"]
    ].head(20).to_dict("records")


def test_community_reports_contain_no_benchmark_answer_leakage(
    expanded_snapshot: tuple[Path, dict[str, Any]],
) -> None:
    output, _ = expanded_snapshot
    reports = pd.read_parquet(output / "community_reports.parquet")
    searchable = "\n".join(
        reports[column].astype(str).str.casefold().str.cat(sep="\n")
        for column in (
            "title",
            "summary",
            "full_content",
            "rating_explanation",
            "full_content_json",
        )
    )
    forbidden = (
        "corpus_bet_max",
        "corpus_bet_max: csd=gikmod03",
        "corpus_water_stability_counts",
        "benchmark_answer",
        "stable=9; unstable=5; total=14",
        "stable=1195; unstable=608; total=1803",
    )
    assert not [token for token in forbidden if token in searchable]


def test_manifest_records_every_official_source_hash(
    expanded_snapshot: tuple[Path, dict[str, Any]],
) -> None:
    _, manifest = expanded_snapshot
    assert set(OFFICIAL_SHA256).issubset(manifest["source_sha256"])
    for source_name, expected_hash in OFFICIAL_SHA256.items():
        assert manifest["source_sha256"][source_name] == expected_hash
