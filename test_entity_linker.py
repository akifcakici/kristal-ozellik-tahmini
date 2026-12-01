from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from entity_linker import EntityLinker, normalize_alias


def unit_linker() -> EntityLinker:
    return EntityLinker(
        {
            "MOF-5": ["SAHYIK"],
            "shared-name": ["AAAAAA", "BBBBBB", "AAAAAA"],
            "[Co(µ-ox)(4atr)2]n": ["VAXCED"],
            "Zn(BDC)(4,4'-Bipy)0.5·(DMF)(H2O)0.5": ["ABCDEF01"],
        },
        known_refcodes=["SAHYIK", "AAAAAA", "BBBBBB", "VAXCED", "ZZZZZZ"],
    )


def test_unique_quoted_alias_resolves_to_graph_seed() -> None:
    result = unit_linker().link("Which CSD code corresponds to 'MOF-5'?")

    assert result.matched
    assert result.canonical_refcodes == ("SAHYIK",)
    assert result.graph_seed_titles == ("MOF::SAHYIK",)
    assert result.mentions[0].kind == "alias"
    assert not result.ambiguous


def test_ambiguous_alias_preserves_every_target_and_marks_hint() -> None:
    result = unit_linker().link(
        "The published alias 'shared-name' is ambiguous. Which structures match?"
    )

    assert result.canonical_refcodes == ("AAAAAA", "BBBBBB")
    assert result.ambiguous
    hint = result.to_hint()
    assert "ALIAS_OF" in hint
    assert "MOF::AAAAAA" in hint
    assert "MOF::BBBBBB" in hint
    assert "retrieve every target" in hint
    assert "property value" in hint


def test_nfkc_casefold_and_whitespace_are_exact_but_unicode_tolerant() -> None:
    result = unit_linker().link("Find the CSD for '[co(μ-ox)(4ATR)2]n'.")

    assert normalize_alias("µ") == normalize_alias("μ")
    assert result.canonical_refcodes == ("VAXCED",)


def test_alias_with_internal_apostrophe_uses_full_maximal_quote() -> None:
    alias = "Zn(BDC)(4,4'-Bipy)0.5·(DMF)(H2O)0.5"
    result = unit_linker().link(
        f"Which canonical CSD refcode corresponds to the MOF name '{alias}'?"
    )

    alias_mentions = [mention for mention in result.mentions if mention.kind == "alias"]
    assert len(alias_mentions) == 1
    assert alias_mentions[0].surface == alias
    assert alias_mentions[0].canonical_refcodes == ("ABCDEF01",)


def test_known_exact_refcode_links_but_unknown_refcode_does_not() -> None:
    known = unit_linker().link("What is reported for CSD ZZZZZZ?")
    unknown = unit_linker().link("What is reported for CSD QQQQQQ?")

    assert known.canonical_refcodes == ("ZZZZZZ",)
    assert known.mentions[0].kind == "csd_refcode"
    assert not unknown.matched
    assert unknown.to_hint() == ""
    assert unknown.augment_query() == unknown.question


def test_lowercase_refcode_requires_explicit_csd_context() -> None:
    linker = EntityLinker({}, known_refcodes=["STABLE"])

    assert not linker.link("This material may remain stable in water.").matched
    assert linker.link("Look up CSD stable.").canonical_refcodes == ("STABLE",)


def test_no_fuzzy_or_substring_alias_matching() -> None:
    linker = unit_linker()

    assert not linker.link("What is known about 'MOF-50'?").matched
    assert not linker.link("What is known about unquoted MOF-5?").matched
    assert not linker.link("What is known about 'mof 5'?").matched


def test_to_dict_is_json_serializable_and_contains_original_query() -> None:
    result = unit_linker().link("Tell me about 'MOF-5'.")

    encoded = json.dumps(result.to_dict(), ensure_ascii=False)
    assert "Tell me about" in encoded
    assert result.augment_query().startswith(result.question)


def test_load_normalized_parquet_and_full_refcode_table(tmp_path: Path) -> None:
    aliases_path = tmp_path / "aliases.parquet"
    mofs_path = tmp_path / "mofs.parquet"
    pd.DataFrame(
        {
            "alias": ["alpha", "alpha", "beta"],
            "refcode": ["AAAAAA", "BBBBBB", "CCCCCC"],
        }
    ).to_parquet(aliases_path, index=False)
    pd.DataFrame({"refcode": ["AAAAAA", "BBBBBB", "CCCCCC", "DDDDDD"]}).to_parquet(
        mofs_path, index=False
    )

    linker = EntityLinker.from_files(aliases_path, mofs_path)

    assert linker.link("Find 'alpha'.").canonical_refcodes == ("AAAAAA", "BBBBBB")
    assert linker.link("Find CSD DDDDDD.").canonical_refcodes == ("DDDDDD",)
    assert linker.stats == {
        "alias_keys": 2,
        "known_refcodes": 4,
        "ambiguous_alias_keys": 1,
    }


def test_load_raw_mapping_splits_names_and_applies_canonical_correction(
    tmp_path: Path,
) -> None:
    mapping_path = tmp_path / "mapping.csv"
    pd.DataFrame(
        {
            "MOF Name": ["first name<|>second name", "third name"],
            "Ref Code": ["EMUYA", "ABCDEF"],
            "Reference": ["10.test/one", "10.test/two"],
        }
    ).to_csv(mapping_path, index=False)

    linker = EntityLinker.from_files(mapping_path)

    assert linker.link("Resolve 'first name'.").canonical_refcodes == ("EMUYAM",)
    assert linker.link("Resolve 'second name'.").canonical_refcodes == ("EMUYAM",)
    assert linker.link("Resolve CSD EMUYA.").canonical_refcodes == ("EMUYAM",)


def test_invalid_table_schema_fails_loudly(tmp_path: Path) -> None:
    invalid_path = tmp_path / "invalid.csv"
    pd.DataFrame({"name": ["MOF-5"], "code": ["SAHYIK"]}).to_csv(
        invalid_path, index=False
    )

    with pytest.raises(ValueError, match="Alias table"):
        EntityLinker.from_files(invalid_path)


def test_full_heldout_entity_cases_if_project_snapshot_is_available() -> None:
    """Regression audit: production code never reads expected benchmark answers."""

    root = Path(__file__).resolve().parent
    aliases_path = root / "mof_graphrag_expanded/output/normalized/aliases.parquet"
    mofs_path = root / "mof_graphrag_expanded/output/normalized/mofs.parquet"
    benchmark_path = root / "data/expanded_benchmark_v2.json"
    if not (aliases_path.is_file() and mofs_path.is_file() and benchmark_path.is_file()):
        pytest.skip("Expanded project snapshot is not present")

    linker = EntityLinker.from_files(aliases_path, mofs_path)
    cases = json.loads(benchmark_path.read_text(encoding="utf-8"))["cases"]
    entity_categories = {
        "unique_alias",
        "ambiguous_alias",
        "water_stability",
        "water_conflict",
        "computational_property",
    }

    for case in cases:
        result = linker.link(case["question"])
        expected = tuple(sorted(case["expected"]["canonical_csd_refcodes"]))
        if case["category"] in entity_categories:
            assert result.canonical_refcodes == expected, case["id"]
        elif case["category"] == "unanswerable":
            assert result.canonical_refcodes == (), case["id"]
