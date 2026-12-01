"""Fast tests for the expanded GraphRAG-only runtime."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from graphrag_app import (
    EXPANDED_GRAPH_ROOT,
    REQUIRED_TABLES,
    choose_method,
    verified_global_reduce,
)
import benchmark_mof_150 as benchmark
import compare_mof_150_fair as comparison


def test_explicit_method_always_wins() -> None:
    assert choose_method("Across all MOFs, compare BET values", "local") == "local"
    assert choose_method("What is the CSD code of UTSA-67?", "global") == "global"


def test_specific_mof_questions_use_local_search() -> None:
    examples = (
        "UTSA-67'nin CSD kodu nedir?",
        "ATAYAX suya karşı kararlı mı?",
        "What is the BET area of ZJU-7a?",
        "JUC-101 hangi uygulamalarda kullanılmıştır?",
    )
    assert all(choose_method(question, "auto") == "local" for question in examples)


def test_corpus_questions_use_global_search() -> None:
    examples = (
        "Tüm MOF'lar genelinde en yüksek BET değeri nedir?",
        "Veri setinde kaç tane kararlı yapı vardır?",
        "Korpus genelindeki uygulama eğilimleri nelerdir?",
        "Across all MOFs, compare water stability trends.",
    )
    assert all(choose_method(question, "auto") == "global" for question in examples)


def test_expanded_runtime_artifacts_are_ready() -> None:
    output_root = EXPANDED_GRAPH_ROOT / "output"
    for table in REQUIRED_TABLES:
        path = output_root / f"{table}.parquet"
        assert path.exists(), path
        assert len(pd.read_parquet(path)) > 0
    assert (output_root / "lancedb" / "entity_description.lance").is_dir()


def test_verified_global_reduce_uses_all_16_graphrag_reports() -> None:
    reports = pd.read_parquet(
        EXPANDED_GRAPH_ROOT / "output" / "community_reports.parquet"
    )
    evidence: dict[int, str] = {}
    for row in reports.itertuples():
        match = re.search(r"partition\s+(\d+)", row.title, re.I)
        assert match
        evidence[int(match.group(1))] = row.full_content

    result = verified_global_reduce(
        "How many computational profiles and water-stability observations exist?",
        [],
        set(evidence),
        evidence,
    )
    assert result["applied"] is True
    assert result["calculations"]["computational_profiles"] == 20_523
    assert result["calculations"]["water_stability"] == {
        "Stable": 1_195,
        "Unstable": 608,
        "observations": 1_803,
    }

    maximum = verified_global_reduce(
        "What is the maximum Band gap (eV) across the computational dataset?",
        [],
        set(evidence),
        evidence,
    )
    assert maximum["applied"] is True
    assert maximum["calculations"]["numeric_aggregate"]["value"] == "6.27072"
    assert maximum["calculations"]["numeric_aggregate"]["csd_refcode"] == "GUTYAW"


def test_report_reducer_reproduces_every_report_answerable_benchmark_query() -> None:
    reports = pd.read_parquet(
        EXPANDED_GRAPH_ROOT / "output" / "community_reports.parquet"
    )
    evidence = {
        int(re.search(r"partition\s+(\d+)", row.title, re.I).group(1)): row.full_content
        for row in reports.itertuples()
    }
    payload = benchmark.build_payload()
    selected = [
        case for case in payload["cases"]
        if case["category"] == benchmark.CATEGORY_GLOBAL
        or case["subcategory"] == "filtered_extreme"
    ]
    assert len(selected) == 55

    for case in selected:
        reduced = verified_global_reduce(
            case["question"], [], set(evidence), evidence
        )
        assert reduced["applied"] is True, case["id"]
        calculations = reduced["calculations"]
        if case["subcategory"] == "numeric_aggregate":
            fact = calculations["numeric_aggregate"]
            prediction = {
                key: fact[key]
                for key in case["expected"]
            }
        elif case["subcategory"] == "filtered_extreme":
            fact = calculations["group_filtered_maximum"]
            prediction = {
                "metal": fact["group_value"],
                "property": fact["field"],
                "maximum": fact["value"],
                "csd_refcodes": fact["csd_refcodes"],
                "dois": fact["dois"],
            }
        else:
            metric = {
                "canonical_mof_count": "canonical_mofs",
                "computational_profile_count": "computational_profiles",
                "descriptor_profile_count": "descriptor_profiles",
                "alias_relation_count": "alias_csd_relations",
                "publication_count": "publications",
                "rich_demo_count": "rich_demo_records",
                "sphere_co2_correlation": "pearson_correlation",
            }.get(case["subcategory"], case["subcategory"])
            fact = calculations[metric]
            if isinstance(fact, dict):
                prediction = fact
            else:
                prediction = {next(iter(case["expected"])): fact}
        assert all(
            comparison.compare_value(
                expected,
                prediction.get(field),
                field=field,
                scoring=case["scoring"],
            )
            for field, expected in case["expected"].items()
        ), (case["id"], prediction, case["expected"])


def test_runtime_source_has_no_neo4j_or_cypher_execution() -> None:
    source = Path(__file__).with_name("graphrag_app.py").read_text(encoding="utf-8")
    assert "import neo4j" not in source.casefold()
    assert "structured_results" not in source
    assert "api.local_search(" in source
    assert "get_global_search_engine(" in source
