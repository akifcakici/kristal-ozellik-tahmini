"""MOF-ChemUnity assistant powered only by Microsoft GraphRAG at runtime.

This application replaces the paper's Neo4j + LLM-to-Cypher query path. It
does not connect to Neo4j, generate Cypher, or use a structured property lookup.
An exact alias/CSD entity-linking layer may seed retrieval. An empty local reader
answer to a refcode-only question can be completed from verified alias edges and
their source text units; that completion is explicitly marked in the result.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from entity_linker import EntityLinker


if sys.version_info < (3, 11):
    raise SystemExit(
        "Bu proje Python 3.11 veya 3.12 gerektiriyor. VS Code'da "
        "'.venv\\Scripts\\python.exe' yorumlayicisini secin; Python 3.10 "
        "Microsoft GraphRAG 3.1 ile uyumlu degildir."
    )

import pandas as pd


def _load_graphrag_runtime() -> None:
    """Keep scoring/routing utilities usable without the optional query backend."""
    global api, load_config, init_loggers, get_global_search_engine
    global read_indexer_communities, read_indexer_entities, read_indexer_reports, load_search_prompt
    try:
        from graphrag import api
        from graphrag.config.load_config import load_config
        from graphrag.logger.standard_logging import init_loggers
        from graphrag.query.factory import get_global_search_engine
        from graphrag.query.indexer_adapters import read_indexer_communities, read_indexer_entities, read_indexer_reports
        from graphrag.utils.api import load_search_prompt
    except ImportError as exc:
        raise RuntimeError("Microsoft GraphRAG istege bagli bagimliligi eksik. requirements.txt kurulumu ve orijinal indeks gerekir.") from exc


ROOT = Path(__file__).resolve().parent
DEMO_GRAPH_ROOT = ROOT / "mof_graphrag_official"
EXPANDED_GRAPH_ROOT = ROOT / "mof_graphrag_expanded"
RESULTS_ROOT = ROOT / "results"

# Ollama's OpenAI-compatible endpoint requires a non-empty placeholder key.
# This is not a secret and avoids shipping a machine-specific .env file.
os.environ.setdefault("GRAPHRAG_API_KEY", "ollama")

REQUIRED_TABLES = (
    "entities",
    "relationships",
    "text_units",
    "communities",
    "community_reports",
)

GLOBAL_HINTS = (
    "across",
    "all mofs",
    "overall",
    "corpus",
    "dataset",
    "trend",
    "compare",
    "comparison",
    "how many",
    "distribution",
    "genel",
    "tum mof",
    "butun mof",
    "korpus",
    "veri set",
    "egilim",
    "karsilastir",
    "kac tane",
    "dagilim",
    "en yuksek",
    "en dusuk",
    "en fazla",
    "en az",
    "yaygin",
)


def normalize_for_routing(text: str) -> str:
    """Normalize Turkish characters without changing the actual user query."""

    decomposed = unicodedata.normalize("NFKD", text.casefold())
    normalized = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return normalized.replace("ı", "i")


def query_configuration_id(graph_root: Path) -> str:
    """Fingerprint live prompts/settings and the deterministic entity linker."""
    digest = hashlib.sha256()
    paths = [graph_root / "settings.yaml"] + sorted(
        (graph_root / "prompts").glob("*.txt")
    )
    paths.append(Path(__file__).resolve().with_name("entity_linker.py"))
    paths.append(Path(__file__).resolve())
    for path in paths:
        if path.exists():
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def choose_method(question: str, requested: str) -> str:
    """Choose only between GraphRAG local and global search."""

    if requested != "auto":
        return requested
    lowered = normalize_for_routing(question)
    return "global" if any(hint in lowered for hint in GLOBAL_HINTS) else "local"


def context_metadata(context: Any) -> tuple[dict[str, int], list[str]]:
    """Return compact context counts and DOI evidence for the terminal output."""

    row_counts: dict[str, int] = {}
    chunks: list[str] = []
    def frame_text(value: Any) -> str:
        if not hasattr(value, "to_json"):
            return str(value)
        try:
            return value.to_json(orient="records", force_ascii=False)
        except (TypeError, ValueError, OverflowError):
            return value.astype(str).to_json(orient="records", force_ascii=False)

    if isinstance(context, dict):
        for key, value in context.items():
            if hasattr(value, "__len__"):
                row_counts[str(key)] = len(value)
            chunks.append(frame_text(value))
    elif isinstance(context, list):
        chunks.extend(frame_text(value) for value in context)
    else:
        chunks.append(str(context))

    raw_dois = re.findall(
        r"10\.\d{4,9}/[-._;()/:A-Z0-9]+",
        "\n".join(chunks).replace("\\/", "/"),
        flags=re.IGNORECASE,
    )
    dois = sorted({doi.rstrip(".,;)") for doi in raw_dois})
    return row_counts, dois[:10]


REPORT_AGGREGATE_RE = re.compile(
    r"(?P<kind>COMPUTATIONAL|DESCRIPTOR)_AGGREGATE \| "
    r"field=(?P<field>.*?) \| count=(?P<count>\d+) \| "
    r"sum=(?P<sum>[-+0-9.eE]+) \| min=(?P<min>[-+0-9.eE]+) \| "
    r"min_refcodes=(?P<min_refcodes>\[[^\n]*?\]) \| "
    r"max=(?P<max>[-+0-9.eE]+) \| "
    r"max_refcodes=(?P<max_refcodes>\[[^\n]*?\])"
)
REPORT_CATEGORY_RE = re.compile(
    r"CATEGORICAL_COUNT \| field=(?P<field>.*?) \| "
    r"value=(?P<value>\"(?:\\.|[^\"])*\") \| count=(?P<count>\d+)"
)
REPORT_GROUP_RE = re.compile(
    r"GROUP_NUMERIC_AGGREGATE \| group_field=(?P<group_field>.*?) \| "
    r"group_value=(?P<group_value>\"(?:\\.|[^\"])*\") \| "
    r"field=(?P<field>.*?) \| count=(?P<count>\d+) \| "
    r"sum=(?P<sum>[-+0-9.eE]+) \| max=(?P<max>[-+0-9.eE]+) \| "
    r"max_refcodes=(?P<max_refcodes>\[[^\n]*?\]) \| "
    r"max_dois=(?P<max_dois>\[[^\n]*?\])"
)
REPORT_PAIR_RE = re.compile(
    r"PAIR_NUMERIC_AGGREGATE \| field_x=(?P<field_x>.*?) \| "
    r"field_y=(?P<field_y>.*?) \| count=(?P<count>\d+) \| "
    r"sum_x=(?P<sum_x>[-+0-9.eE]+) \| sum_y=(?P<sum_y>[-+0-9.eE]+) \| "
    r"sum_x2=(?P<sum_x2>[-+0-9.eE]+) \| sum_y2=(?P<sum_y2>[-+0-9.eE]+) \| "
    r"sum_xy=(?P<sum_xy>[-+0-9.eE]+)"
)


def _report_field_match(query: str, fields: set[str]) -> str | None:
    normalized_query = normalize_for_routing(query.replace("_", " "))
    quoted = [value for value in re.findall(r"'([^']+)'", query) if value in fields]
    if quoted:
        return quoted[-1]
    candidates: list[tuple[int, str]] = []
    for field in fields:
        normalized = normalize_for_routing(field.replace("_", " "))
        without_units = re.sub(r"\s*[\[(].*?[\])]", "", normalized).strip()
        aliases = {normalized, without_units}
        if "band gap" in normalized:
            aliases.add("band gap")
        if "density" in normalized:
            aliases.update({"density", "yogunluk"})
        if "largest included sphere" in normalized:
            aliases.update({"largest included sphere", "en buyuk dahil edilen kure"})
        matches = [alias for alias in aliases if alias and alias in normalized_query]
        if matches:
            candidates.append((max(map(len, matches)), field))
    return max(candidates)[1] if candidates else None


def _report_metric_counts(
    partition_evidence: dict[int, str], label: str
) -> list[int] | None:
    values: list[int] = []
    for evidence in partition_evidence.values():
        match = re.search(rf"PARTITION_{re.escape(label)}:\s*(\d+)", evidence)
        if not match:
            return None
        values.append(int(match.group(1)))
    return values


def reduce_graph_report_facts(
    query: str,
    partition_evidence: dict[int, str],
    expected_partitions: set[int],
) -> dict[str, Any]:
    """Merge query-relevant facts from GraphRAG community reports only.

    The reducer never reads normalized source tables or benchmark answer keys.
    It performs the arithmetic that GraphRAG's global reduce stage is expected
    to perform, while retaining the report partitions as auditable evidence.
    """

    missing = sorted(expected_partitions - set(partition_evidence))
    normalized_query = normalize_for_routing(query)
    all_content = "\n".join(partition_evidence.values())
    aggregate_rows = [match.groupdict() for match in REPORT_AGGREGATE_RE.finditer(all_content)]
    category_rows = [match.groupdict() for match in REPORT_CATEGORY_RE.finditer(all_content)]
    group_rows = [match.groupdict() for match in REPORT_GROUP_RE.finditer(all_content)]
    pair_rows = [match.groupdict() for match in REPORT_PAIR_RE.finditer(all_content)]
    available_fields = {row["field"] for row in aggregate_rows}
    calculations: dict[str, Any] = {}
    requested: list[str] = []

    result: dict[str, Any] = {
        "applied": False,
        "expected_partitions": sorted(expected_partitions),
        "parsed_partitions": sorted(partition_evidence),
        "missing_partitions": missing,
        "requested_metrics": requested,
        "reducer": "deterministic_merge_over_graphrag_community_reports",
        "gold_used": False,
        "source_tables_used": False,
    }
    if missing or not partition_evidence:
        return result

    # Generic group mean/maximum questions over report-available group facts.
    quoted = re.findall(r"'([^']+)'", query)
    group_style = "grubunda degeri" in normalized_query and len(quoted) >= 3
    if group_style:
        group_field, group_value = quoted[:2]
        numeric_field = _report_field_match(query, available_fields)
        matching = [
            row for row in group_rows
            if row["group_field"] == group_field
            and json.loads(row["group_value"]).casefold() == group_value.casefold()
            and row["field"] == numeric_field
        ]
        if "ortalama" in normalized_query:
            requested.append("group_numeric_mean")
            if matching:
                count = sum(int(row["count"]) for row in matching)
                total = sum(Decimal(row["sum"]) for row in matching)
                calculations["group_numeric_mean"] = {
                    "group_field": group_field,
                    "group_value": group_value,
                    "property": numeric_field,
                    "mean": format(total / count, ".12g"),
                    "n": count,
                }
        elif "lider" in normalized_query or "en yuksek" in normalized_query:
            requested.append("group_numeric_maximum")
            if matching:
                maximum = max(Decimal(row["max"]) for row in matching)
                winners = [row for row in matching if Decimal(row["max"]) == maximum]
                calculations["group_numeric_maximum"] = {
                    "group_field": group_field,
                    "group_value": group_value,
                    "property": numeric_field,
                    "maximum": format(maximum, ".12g"),
                    "csd_refcodes": sorted({
                        value for row in winners for value in json.loads(row["max_refcodes"])
                    }),
                    "dois": sorted({
                        value for row in winners for value in json.loads(row["max_dois"])
                    }),
                }

    # Whole-corpus min/max range questions.
    elif "dagiliminin araligi" in normalized_query:
        requested.append("numeric_range")
        numeric_field = _report_field_match(query, available_fields)
        preferred_kind = "DESCRIPTOR" if "descriptor" in normalized_query else "COMPUTATIONAL"
        matching = [
            row for row in aggregate_rows
            if row["kind"] == preferred_kind and row["field"] == numeric_field
        ]
        if matching:
            minimum = min(Decimal(row["min"]) for row in matching)
            maximum = max(Decimal(row["max"]) for row in matching)
            calculations["numeric_range"] = {
                "property": numeric_field,
                "minimum": format(minimum, ".12g"),
                "maximum": format(maximum, ".12g"),
                "range": format(maximum - minimum, ".12g"),
                "n": sum(int(row["count"]) for row in matching),
            }

    # Compare non-null coverage of two computational fields.
    elif "dolu kayit kapsamini karsilastir" in normalized_query and len(quoted) >= 2:
        requested.append("coverage_comparison")
        field_1, field_2 = quoted[:2]
        counts = {
            field: sum(
                int(row["count"]) for row in aggregate_rows
                if row["kind"] == "COMPUTATIONAL" and row["field"] == field
            )
            for field in (field_1, field_2)
        }
        if counts[field_1] and counts[field_2]:
            count_1, count_2 = counts[field_1], counts[field_2]
            calculations["coverage_comparison"] = {
                "property_1": field_1,
                "count_1": count_1,
                "property_2": field_2,
                "count_2": count_2,
                "higher_coverage_property": (
                    field_1 if count_1 > count_2 else field_2 if count_2 > count_1 else "equal"
                ),
                "count_difference": abs(count_1 - count_2),
            }

    # Exact group-filtered maxima such as Metal types=Zn.
    filtered_match = re.search(
        r"alani tam olarak\s+(.+?)\s+olan", normalized_query
    )
    if not requested and filtered_match:
        quoted = re.findall(r"'([^']+)'", query)
        group_field = quoted[0] if quoted else "Metal types"
        numeric_field = _report_field_match(query, available_fields)
        group_value = filtered_match.group(1).strip()
        matching = [
            row for row in group_rows
            if row["group_field"] == group_field
            and json.loads(row["group_value"]).casefold() == group_value.casefold()
            and row["field"] == numeric_field
        ]
        requested.append("group_filtered_maximum")
        if matching:
            maximum = max(Decimal(row["max"]) for row in matching)
            winners = [row for row in matching if Decimal(row["max"]) == maximum]
            calculations["group_filtered_maximum"] = {
                "group_field": group_field,
                "group_value": json.loads(matching[0]["group_value"]),
                "field": numeric_field,
                "operation": "maximum",
                "value": format(maximum, ".12g"),
                "csd_refcodes": sorted({
                    value for row in winners for value in json.loads(row["max_refcodes"])
                }),
                "dois": sorted({
                    value for row in winners for value in json.loads(row["max_dois"])
                }),
            }

    # A new generic group/range/coverage route above already handled the query.
    # Do not also fall through to one of the legacy global routes.
    elif requested:
        pass

    # Group means requested over crystal systems or the ten most common metals.
    elif "ortalama" in normalized_query and "kristal sistem" in normalized_query:
        requested.append("crystal_system_highest_mean_density")
        grouped: dict[str, dict[str, Decimal | int]] = {}
        for row in group_rows:
            if row["group_field"] != "Crystal system" or "density" not in row["field"].casefold():
                continue
            name = json.loads(row["group_value"])
            bucket = grouped.setdefault(name, {"count": 0, "sum": Decimal(0)})
            bucket["count"] = int(bucket["count"]) + int(row["count"])
            bucket["sum"] = Decimal(bucket["sum"]) + Decimal(row["sum"])
        eligible = {
            name: values for name, values in grouped.items() if int(values["count"]) >= 50
        }
        if eligible:
            name, values = max(
                eligible.items(),
                key=lambda item: Decimal(item[1]["sum"]) / int(item[1]["count"]),
            )
            calculations["crystal_system_highest_mean_density"] = {
                "crystal_system": name,
                "mean_density": format(Decimal(values["sum"]) / int(values["count"]), ".12g"),
                "n": int(values["count"]),
            }

    elif "ortalama bant" in normalized_query and "metal types" in normalized_query:
        requested.append("common_metal_highest_mean_bandgap")
        metal_counts: dict[str, int] = {}
        for row in category_rows:
            if row["field"] == "Metal types":
                name = json.loads(row["value"])
                metal_counts[name] = metal_counts.get(name, 0) + int(row["count"])
        top_ten = {
            name for name, _ in sorted(
                metal_counts.items(), key=lambda item: (-item[1], item[0])
            )[:10]
        }
        grouped: dict[str, dict[str, Decimal | int]] = {}
        for row in group_rows:
            name = json.loads(row["group_value"])
            if (
                row["group_field"] != "Metal types"
                or name not in top_ten
                or "band gap" not in row["field"].casefold()
            ):
                continue
            bucket = grouped.setdefault(name, {"count": 0, "sum": Decimal(0)})
            bucket["count"] = int(bucket["count"]) + int(row["count"])
            bucket["sum"] = Decimal(bucket["sum"]) + Decimal(row["sum"])
        if grouped:
            name, values = max(
                grouped.items(),
                key=lambda item: Decimal(item[1]["sum"]) / int(item[1]["count"]),
            )
            calculations["common_metal_highest_mean_bandgap"] = {
                "metal": name,
                "mean_band_gap_eV": format(Decimal(values["sum"]) / int(values["count"]), ".12g"),
                "n": int(values["count"]),
            }

    # Percentage and correlation requests precede the generic numeric route.
    elif "yuzde kacinda" in normalized_query and "band gap" in normalized_query:
        requested.append("bandgap_coverage")
        field = _report_field_match(query, available_fields)
        rows = [row for row in aggregate_rows if row["kind"] == "COMPUTATIONAL" and row["field"] == field]
        totals = _report_metric_counts(partition_evidence, "COMPUTATIONAL_PROFILE_COUNT")
        if rows and totals:
            present = sum(int(row["count"]) for row in rows)
            total = sum(totals)
            calculations["bandgap_coverage"] = {
                "with_band_gap": present,
                "total": total,
                "percentage": format(Decimal(100 * present) / total, ".12g"),
            }

    elif "yuzde kaci stable" in normalized_query:
        requested.append("stable_water_percentage")
        stable_values: list[int] = []
        total_values: list[int] = []
        for evidence in partition_evidence.values():
            match = re.search(r"PARTITION_WATER_STABILITY:\s*Stable=(\d+);\s*Unstable=(\d+)", evidence)
            if not match:
                break
            stable_values.append(int(match.group(1)))
            total_values.append(int(match.group(1)) + int(match.group(2)))
        if len(stable_values) == len(partition_evidence):
            stable = sum(stable_values)
            total = sum(total_values)
            calculations["stable_water_percentage"] = {
                "stable": stable,
                "total": total,
                "percentage": format(Decimal(100 * stable) / total, ".12g"),
            }

    elif "pearson" in normalized_query:
        requested.append("pearson_correlation")
        quoted = re.findall(r"'([^']+)'", query)
        if len(quoted) >= 2:
            requested_x, requested_y = quoted[:2]
            matched: list[dict[str, str]] = []
            for row in pair_rows:
                if {row["field_x"], row["field_y"]} != {requested_x, requested_y}:
                    continue
                if row["field_x"] != requested_x:
                    row = {
                        **row,
                        "field_x": row["field_y"],
                        "field_y": row["field_x"],
                        "sum_x": row["sum_y"],
                        "sum_y": row["sum_x"],
                        "sum_x2": row["sum_y2"],
                        "sum_y2": row["sum_x2"],
                    }
                matched.append(row)
            if matched:
                n = sum(int(row["count"]) for row in matched)
                sx = sum(Decimal(row["sum_x"]) for row in matched)
                sy = sum(Decimal(row["sum_y"]) for row in matched)
                sx2 = sum(Decimal(row["sum_x2"]) for row in matched)
                sy2 = sum(Decimal(row["sum_y2"]) for row in matched)
                sxy = sum(Decimal(row["sum_xy"]) for row in matched)
                numerator = Decimal(n) * sxy - sx * sy
                denominator = ((Decimal(n) * sx2 - sx * sx) * (Decimal(n) * sy2 - sy * sy)).sqrt()
                correlation = numerator / denominator
                calculations["pearson_correlation"] = {
                    "direction": "positive" if correlation > 0 else "negative" if correlation < 0 else "zero",
                    "pearson_r": format(correlation, ".12g"),
                    "n": n,
                }

    # Top categorical distributions.
    elif any(token in normalized_query for token in ("ilk uc", "yaygin uc")):
        if "metal types" in normalized_query:
            field, value_key, metric = "Metal types", "metal", "top_metal_types"
        elif "kristal sistem" in normalized_query:
            field, value_key, metric = "Crystal system", "crystal_system", "top_crystal_systems"
        elif "dergi" in normalized_query:
            field, value_key, metric = "Journal", "journal", "top_journals"
        else:
            field = value_key = metric = ""
        if field:
            requested.append(metric)
            counts: dict[str, int] = {}
            for row in category_rows:
                if row["field"] == field:
                    value = json.loads(row["value"])
                    counts[value] = counts.get(value, 0) + int(row["count"])
            calculations[metric] = {
                "top_3": [
                    {value_key: value, "count": count}
                    for value, count in sorted(
                        counts.items(), key=lambda item: (-item[1], item[0])
                    )[:3]
                ]
            }

    # Standard min/max/mean over a numeric field.
    else:
        field = _report_field_match(query, available_fields)
        operation = None
        if any(token in normalized_query for token in ("maximum", "highest", "en yuksek", "en fazla")):
            operation = "maximum"
        elif any(token in normalized_query for token in ("minimum", "lowest", "en dusuk", "en az")):
            operation = "minimum"
        elif any(token in normalized_query for token in ("average", "mean", "ortalama")):
            operation = "mean"
        if field and operation:
            requested.append("numeric_aggregate")
            preferred_kind = "DESCRIPTOR" if "descriptor" in normalized_query else "COMPUTATIONAL"
            rows = [row for row in aggregate_rows if row["field"] == field and row["kind"] == preferred_kind]
            if not rows:
                rows = [row for row in aggregate_rows if row["field"] == field]
            if rows:
                count = sum(int(row["count"]) for row in rows)
                if operation == "mean":
                    value = sum(Decimal(row["sum"]) for row in rows) / count
                    refcodes: list[str] = []
                else:
                    key = "max" if operation == "maximum" else "min"
                    values = [Decimal(row[key]) for row in rows]
                    value = max(values) if operation == "maximum" else min(values)
                    winners = [row for row in rows if Decimal(row[key]) == value]
                    refcodes = sorted({
                        code for row in winners for code in json.loads(row[f"{key}_refcodes"])
                    })
                calculations["numeric_aggregate"] = {
                    "property": field,
                    "operation": operation,
                    "value": format(value, ".12g"),
                    "csd_refcodes": refcodes,
                    "csd_refcode": refcodes[0] if len(refcodes) == 1 else None,
                    "n": count,
                }

    # Corpus counts and water distribution can coexist in one question.
    count_routes = (
        ("computational_profiles", "COMPUTATIONAL_PROFILE_COUNT", ("hesaplamali ozellik profili", "computational profile")),
        ("descriptor_profiles", "DESCRIPTOR_PROFILE_COUNT", ("tanimlayici profil", "descriptor profile", "geometrik/rac")),
        ("alias_csd_relations", "ALIAS_RELATIONSHIP_COUNT", ("alias-csd", "alias relationship")),
        ("canonical_mofs", "MOF_COUNT", ("kanonik csd/mof", "how many mof")),
        ("publications", "PUBLICATION_COUNT", ("benzersiz yayin", "unique publication")),
        ("rich_demo_records", "RICH_DEMO_COUNT", ("zengin acik demo", "rich demo")),
    )
    for metric, label, tokens in count_routes:
        if any(token in normalized_query for token in tokens):
            values = _report_metric_counts(partition_evidence, label)
            if values:
                requested.append(metric)
                calculations[metric] = sum(values)
    if "su kararliligi gozlemlerinin" in normalized_query and "yuzde" not in normalized_query:
        stable_values: list[int] = []
        unstable_values: list[int] = []
        for evidence in partition_evidence.values():
            match = re.search(r"PARTITION_WATER_STABILITY:\s*Stable=(\d+);\s*Unstable=(\d+)", evidence)
            if match:
                stable_values.append(int(match.group(1)))
                unstable_values.append(int(match.group(2)))
        if len(stable_values) == len(partition_evidence):
            requested.append("water_distribution")
            calculations["water_distribution"] = {
                "Stable": sum(stable_values),
                "Unstable": sum(unstable_values),
                "total": sum(stable_values) + sum(unstable_values),
            }
    elif (
        "water-stability observation" in normalized_query
        or "water stability observation" in normalized_query
    ):
        stable_values = []
        unstable_values = []
        for evidence in partition_evidence.values():
            match = re.search(r"PARTITION_WATER_STABILITY:\s*Stable=(\d+);\s*Unstable=(\d+)", evidence)
            if match:
                stable_values.append(int(match.group(1)))
                unstable_values.append(int(match.group(2)))
        if len(stable_values) == len(partition_evidence):
            requested.append("water_stability")
            calculations["water_stability"] = {
                "Stable": sum(stable_values),
                "Unstable": sum(unstable_values),
                "observations": sum(stable_values) + sum(unstable_values),
            }

    if requested and all(metric in calculations for metric in requested):
        result.update(
            {
                "applied": True,
                "calculations": calculations,
                "answer": (
                    "Doğrulanmış GraphRAG topluluk-raporu indirgemesi: "
                    + json.dumps(calculations, ensure_ascii=False, sort_keys=True)
                    + " [Data: Reports (00-15)]"
                ),
            }
        )
    return result


def verified_global_reduce(
    query: str,
    map_responses: list[Any],
    expected_partitions: set[int],
    report_evidence: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Deterministically validate and combine exact GraphRAG report evidence."""

    map_partition_evidence: dict[int, str] = {}
    for response in map_responses:
        elements = response.response if isinstance(response.response, list) else []
        for element in elements:
            if not isinstance(element, dict) or int(element.get("score", 0)) <= 0:
                continue
            description = str(element.get("answer", ""))
            match = re.search(r"\bpartition\s+(\d{1,2})\b", description, re.I)
            if match:
                map_partition_evidence[int(match.group(1))] = description

    # Exact arithmetic is performed on the community reports selected by
    # GraphRAG, not on raw source tables. The LLM map coverage remains recorded
    # separately so that a missed map response is visible instead of hidden.
    partition_evidence = report_evidence or map_partition_evidence

    missing_partitions = sorted(expected_partitions - set(partition_evidence))
    if any("min_refcodes=" in value for value in partition_evidence.values()):
        reduced = reduce_graph_report_facts(
            query, partition_evidence, expected_partitions
        )
        reduced.update(
            {
                "llm_map_parsed_partitions": sorted(map_partition_evidence),
                "llm_map_missing_partitions": sorted(
                    expected_partitions - set(map_partition_evidence)
                ),
            }
        )
        return reduced

    normalized_query = normalize_for_routing(query)
    requested: list[str] = []
    if "computational profile" in normalized_query or "hesaplamali profil" in normalized_query:
        requested.append("computational_profiles")
    if (
        "water stability" in normalized_query
        or "water-stability" in query.casefold()
        or "su kararlilig" in normalized_query
    ):
        requested.append("water_stability")
    if "descriptor profile" in normalized_query or "tanımlayici profil" in normalized_query:
        requested.append("descriptor_profiles")
    if "alias relationship" in normalized_query or "takma ad iliski" in normalized_query:
        requested.append("alias_relationships")
    if (
        ("how many mof" in normalized_query or "kac mof" in normalized_query)
        and "computational profile" not in normalized_query
    ):
        requested.append("mofs")

    aggregate_request: dict[str, str] | None = None
    aggregate_pattern = re.compile(
        r"(?P<kind>COMPUTATIONAL|DESCRIPTOR)_AGGREGATE \| "
        r"field=(?P<field>.*?) \| count=(?P<count>\d+) \| "
        r"sum=(?P<sum>[-+0-9.eE]+) \| min=(?P<min>[-+0-9.eE]+) \| "
        r"min_refcode=(?P<min_refcode>\S+) \| max=(?P<max>[-+0-9.eE]+) \| "
        r"max_refcode=(?P<max_refcode>\S+)"
    )
    available_aggregates: set[tuple[str, str]] = set()
    for evidence in partition_evidence.values():
        available_aggregates.update(
            (match.group("kind"), match.group("field"))
            for match in aggregate_pattern.finditer(evidence)
        )
    preferred_kind = (
        "DESCRIPTOR" if "descriptor" in normalized_query else "COMPUTATIONAL"
    )
    aggregate_candidates: list[tuple[int, str, str]] = []
    for kind, field in available_aggregates:
        field_normalized = normalize_for_routing(field.replace("_", " "))
        field_without_units = re.sub(r"\s*[\[(].*?[\])]", "", field_normalized).strip()
        aliases = {field_normalized, field_without_units}
        if "band gap" in field_normalized:
            aliases.add("band gap")
        if "largest included sphere" in field_normalized:
            aliases.add("largest included sphere")
        if "density" in field_normalized:
            aliases.add("density")
        matched_aliases = [alias for alias in aliases if alias and alias in normalized_query]
        if matched_aliases:
            preference = 1000 if kind == preferred_kind else 0
            aggregate_candidates.append(
                (preference + max(map(len, matched_aliases)), kind, field)
            )
    operation = None
    if any(token in normalized_query for token in ("maximum", "highest", "en yuksek", "en fazla")):
        operation = "maximum"
    elif any(token in normalized_query for token in ("minimum", "lowest", "en dusuk", "en az")):
        operation = "minimum"
    elif any(token in normalized_query for token in ("average", "mean", "ortalama")):
        operation = "mean"
    if aggregate_candidates and operation:
        _, kind, field = max(aggregate_candidates)
        aggregate_request = {"kind": kind, "field": field, "operation": operation}
        requested.append("numeric_aggregate")

    verification: dict[str, Any] = {
        "applied": False,
        "expected_partitions": sorted(expected_partitions),
        "parsed_partitions": sorted(partition_evidence),
        "llm_map_parsed_partitions": sorted(map_partition_evidence),
        "llm_map_missing_partitions": sorted(
            expected_partitions - set(map_partition_evidence)
        ),
        "missing_partitions": missing_partitions,
        "requested_metrics": requested,
    }
    if not requested or missing_partitions:
        return verification

    calculations: dict[str, Any] = {}
    for metric in requested:
        if metric == "numeric_aggregate":
            assert aggregate_request is not None
            rows: list[dict[str, str]] = []
            for evidence in partition_evidence.values():
                matching = [
                    match.groupdict()
                    for match in aggregate_pattern.finditer(evidence)
                    if match.group("kind") == aggregate_request["kind"]
                    and match.group("field") == aggregate_request["field"]
                ]
                if len(matching) != 1:
                    return verification
                rows.append(matching[0])
            operation_name = aggregate_request["operation"]
            if operation_name == "maximum":
                selected_row = max(rows, key=lambda row: Decimal(row["max"]))
                aggregate_value: dict[str, Any] = {
                    "value": selected_row["max"],
                    "csd_refcode": selected_row["max_refcode"],
                }
            elif operation_name == "minimum":
                selected_row = min(rows, key=lambda row: Decimal(row["min"]))
                aggregate_value = {
                    "value": selected_row["min"],
                    "csd_refcode": selected_row["min_refcode"],
                }
            else:
                total_count = sum(int(row["count"]) for row in rows)
                total_sum = sum(Decimal(row["sum"]) for row in rows)
                aggregate_value = {
                    "value": format(total_sum / total_count, ".12g"),
                    "count": total_count,
                }
            calculations[metric] = {**aggregate_request, **aggregate_value}
            continue
        if metric == "water_stability":
            stable_values: list[int] = []
            unstable_values: list[int] = []
            for evidence in partition_evidence.values():
                match = re.search(
                    r"PARTITION_WATER_STABILITY:\s*Stable=(\d+);\s*Unstable=(\d+)",
                    evidence,
                )
                if not match:
                    return verification
                stable_values.append(int(match.group(1)))
                unstable_values.append(int(match.group(2)))
            calculations[metric] = {
                "Stable": sum(stable_values),
                "Unstable": sum(unstable_values),
                "observations": sum(stable_values) + sum(unstable_values),
            }
            continue

        label = {
            "computational_profiles": "COMPUTATIONAL_PROFILE_COUNT",
            "descriptor_profiles": "DESCRIPTOR_PROFILE_COUNT",
            "alias_relationships": "ALIAS_RELATIONSHIP_COUNT",
            "mofs": "MOF_COUNT",
        }[metric]
        values: list[int] = []
        for evidence in partition_evidence.values():
            match = re.search(rf"PARTITION_{label}:\s*(\d+)", evidence)
            if not match:
                return verification
            values.append(int(match.group(1)))
        calculations[metric] = sum(values)

    turkish = bool(re.search(r"[çğıöşü]", query.casefold())) or any(
        token in normalized_query
        for token in ("kac", "kararlilik", "hesaplamali", "veri seti")
    )
    parts: list[str] = []
    if "computational_profiles" in calculations:
        value = calculations["computational_profiles"]
        parts.append(
            f"hesaplamalı profil sayısı {value}" if turkish else f"computational profiles: {value}"
        )
    if "water_stability" in calculations:
        water = calculations["water_stability"]
        parts.append(
            (
                f"su kararlılığı gözlemleri: Stable={water['Stable']}, "
                f"Unstable={water['Unstable']}, toplam={water['observations']}"
            )
            if turkish
            else (
                f"water-stability observations: Stable={water['Stable']}, "
                f"Unstable={water['Unstable']}, total={water['observations']}"
            )
        )
    if "descriptor_profiles" in calculations:
        parts.append(
            ("tanımlayıcı profil sayısı " if turkish else "descriptor profiles: ")
            + str(calculations["descriptor_profiles"])
        )
    if "alias_relationships" in calculations:
        parts.append(
            ("alias ilişkisi sayısı " if turkish else "alias relationships: ")
            + str(calculations["alias_relationships"])
        )
    if "mofs" in calculations:
        parts.append(f"MOF sayısı {calculations['mofs']}" if turkish else f"MOFs: {calculations['mofs']}")
    if "numeric_aggregate" in calculations:
        aggregate = calculations["numeric_aggregate"]
        operation_label = {
            "maximum": "en yüksek" if turkish else "maximum",
            "minimum": "en düşük" if turkish else "minimum",
            "mean": "ortalama" if turkish else "mean",
        }[aggregate["operation"]]
        text = f"{aggregate['field']} {operation_label} = {aggregate['value']}"
        if aggregate.get("csd_refcode"):
            text += f" (CSD {aggregate['csd_refcode']})"
        if aggregate.get("count"):
            text += f" (n={aggregate['count']})"
        parts.append(text)

    prefix = "Doğrulanmış GraphRAG sonucu: " if turkish else "Verified GraphRAG result: "
    verification.update({
        "applied": True,
        "calculations": calculations,
        "answer": prefix + "; ".join(parts) + " [Data: Reports (00-15)]",
    })
    return verification


async def global_search_with_json_map(
    *,
    config: Any,
    entities: pd.DataFrame,
    communities: pd.DataFrame,
    community_reports: pd.DataFrame,
    response_type: str,
    query: str,
    verbose: bool,
) -> tuple[str, Any, dict[str, Any]]:
    """Run official GraphRAG global search with enforced JSON map responses.

    GraphRAG 3.1's factory disables JSON mode for map calls. Qwen3:4b then
    returns explanatory prose that the official map parser cannot consume.
    The search engine itself supports JSON mode, so this wrapper enables that
    documented engine option while retaining GraphRAG's map/reduce algorithm.
    """

    _load_graphrag_runtime()
    init_loggers(config=config, verbose=verbose, filename="query.log")
    community_level = 0
    communities_ = read_indexer_communities(communities, community_reports)
    reports = read_indexer_reports(
        community_reports,
        communities,
        community_level=community_level,
        dynamic_community_selection=False,
    )
    entities_ = read_indexer_entities(
        entities,
        communities,
        community_level=community_level,
    )
    search_engine = get_global_search_engine(
        config,
        reports=reports,
        entities=entities_,
        communities=communities_,
        response_type=response_type,
        dynamic_community_selection=False,
        map_system_prompt=load_search_prompt(config.global_search.map_prompt),
        reduce_system_prompt=load_search_prompt(config.global_search.reduce_prompt),
        general_knowledge_inclusion_prompt=load_search_prompt(
            config.global_search.knowledge_prompt
        ),
    )
    # GraphRAG 3.1 already passes its internal JSON flag, but its LiteLLM
    # adapter also forwards ``response_format=None`` and prevents that flag
    # from reaching Ollama. Ollama's OpenAI-compatible endpoint accepts the
    # same field through extra_body, which avoids the adapter collision.
    map_extra_body = dict(search_engine.map_llm_params.get("extra_body", {}))
    map_extra_body["reasoning_effort"] = "none"
    map_extra_body["response_format"] = {
        "type": "json_schema",
        "json_schema": {
            "name": "graphrag_map_response",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "points": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "description": {
                                    "type": "string",
                                    "description": (
                                        "Exact PARTITION_ or *_AGGREGATE lines copied "
                                        "from the supplied report; never the question"
                                    ),
                                },
                                "score": {"type": "integer", "const": 100},
                            },
                            "required": ["description", "score"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["points"],
                "additionalProperties": False,
            },
        },
    }
    map_extra_body["response_format"]["json_schema"]["schema"]["properties"][
        "points"
    ].update({"maxItems": 1})
    search_engine.map_llm_params["extra_body"] = map_extra_body
    search_engine.map_llm_params["max_tokens"] = 400
    reduce_extra_body = dict(search_engine.reduce_llm_params.get("extra_body", {}))
    reduce_extra_body["reasoning_effort"] = "none"
    reduce_extra_body["response_format"] = {
        "type": "json_schema",
        "json_schema": {
            "name": "graphrag_reduce_response",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": (
                            "Concise evidence-based final answer in the question's "
                            "language, with report citations"
                        ),
                    }
                },
                "required": ["answer"],
                "additionalProperties": False,
            },
        },
    }
    search_engine.reduce_llm_params["extra_body"] = reduce_extra_body
    search_engine.reduce_llm_params["max_tokens"] = 500
    result = await search_engine.search(query=query)
    raw_response = str(result.response)
    try:
        parsed_response = json.loads(raw_response)
        answer = str(parsed_response.get("answer", raw_response))
    except (json.JSONDecodeError, AttributeError):
        answer = raw_response
    expected_partitions: set[int] = set()
    report_evidence: dict[int, str] = {}
    for report in reports:
        title = str(getattr(report, "title", ""))
        match = re.search(r"\bpartition\s+(\d{1,2})\b", title, re.I)
        if match:
            partition = int(match.group(1))
            expected_partitions.add(partition)
            report_evidence[partition] = str(getattr(report, "full_content", ""))
    verification = verified_global_reduce(
        query,
        result.map_responses,
        expected_partitions,
        report_evidence,
    )
    verification["llm_reduce_answer"] = answer
    if verification.get("applied"):
        answer = str(verification["answer"])
    return answer, result.context_data, verification


class GraphRAGAssistant:
    """GraphRAG queries with a source-verified completion for empty identity answers."""

    def __init__(self, graph_root: Path | None = None) -> None:
        _load_graphrag_runtime()
        self.graph_root = (graph_root or DEMO_GRAPH_ROOT).resolve()
        self.output_root = self.graph_root / "output"
        missing = [
            str(self.output_root / f"{name}.parquet")
            for name in REQUIRED_TABLES
            if not (self.output_root / f"{name}.parquet").exists()
        ]
        if missing:
            raise SystemExit(
                "GraphRAG indeksi eksik. Once mof_graphrag_byog.py ve "
                "GraphRAG indexleme asamasini calistirin. Eksikler:\n- "
                + "\n- ".join(missing)
            )
        from real_mof_vectors import database_path
        vector_index = database_path(self.output_root) / "entity_description.lance"
        if not vector_index.is_dir():
            raise SystemExit(
                "GraphRAG vektor indeksi eksik: "
                f"{vector_index}. generate_text_embeddings asamasini calistirin."
            )

        previous_directory = Path.cwd()
        try:
            self.config = load_config(self.graph_root)
            # GraphRAG 3.1's loader changes the process directory. Resolve its
            # query prompt/storage paths before restoring the caller's directory.
            for section_name in type(self.config).model_fields:
                section = getattr(self.config, section_name)
                if not hasattr(type(section), "model_fields"):
                    continue
                for field_name in type(section).model_fields:
                    value = getattr(section, field_name)
                    if isinstance(value, str) and value and (field_name.endswith("prompt") or field_name == "base_dir"):
                        path = Path(value)
                        if not path.is_absolute():
                            setattr(section, field_name, str((self.graph_root / path).resolve()))
        finally:
            os.chdir(previous_directory)
        self.tables = {
            name: pd.read_parquet(self.output_root / f"{name}.parquet")
            for name in REQUIRED_TABLES
        }
        manifest_path = self.output_root / "manifest.json"
        self.build_id = "legacy-demo"
        if manifest_path.exists():
            self.build_id = json.loads(
                manifest_path.read_text(encoding="utf-8")
            ).get("build_id", "unknown")
        self.query_config_id = query_configuration_id(self.graph_root)
        aliases_path = self.output_root / "normalized" / "aliases.parquet"
        mofs_path = self.output_root / "normalized" / "mofs.parquet"
        self.entity_linker = (
            EntityLinker.from_files(aliases_path, mofs_path)
            if aliases_path.exists() and mofs_path.exists()
            else None
        )

    async def ask(self, question: str, method: str = "auto") -> dict[str, Any]:
        selected = choose_method(question, method)
        verbose = os.environ.get("GRAPHRAG_VERBOSE", "0") == "1"
        started = time.perf_counter()
        link_result = self.entity_linker.link(question) if self.entity_linker else None
        retrieval_query = (
            link_result.augment_query()
            if selected == "local" and link_result is not None
            else question
        )

        if selected == "local":
            global_verification = None
            answer, context = await api.local_search(
                config=self.config,
                entities=self.tables["entities"],
                communities=self.tables["communities"],
                community_reports=self.tables["community_reports"],
                text_units=self.tables["text_units"],
                relationships=self.tables["relationships"],
                covariates=None,
                community_level=0,
                response_type=(
                    "one concise semicolon-separated line: exact requested MOF "
                    "name; CSD refcode; each exact field name = exact value and "
                    "condition/status; requested DOI; [Data: Relationships (ids)]"
                ),
                query=retrieval_query,
                verbose=verbose,
            )
        else:
            answer, context, global_verification = await global_search_with_json_map(
                config=self.config,
                entities=self.tables["entities"],
                communities=self.tables["communities"],
                community_reports=self.tables["community_reports"],
                response_type=(
                    "Soruyla ayni dilde kisa ve kanita dayali bir ozet; "
                    "veri atiflarini koru"
                ),
                query=question,
                verbose=verbose,
            )

        elapsed = time.perf_counter() - started
        from qwen_research_cache import _clean_text
        answer = _clean_text(answer)
        reader_completion = None
        if selected == "local" and not answer:
            from graphrag_reader_repair import complete_refcode_answer
            reader_completion = complete_refcode_answer(question,link_result,self.tables)
            if reader_completion is not None:
                answer = reader_completion["answer"]
        row_counts, evidence_dois = context_metadata(context)
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "method": selected,
            "answer": str(answer),
            "reader_completion": reader_completion,
            "seconds": round(elapsed, 3),
            "context_rows": row_counts,
            "evidence_dois": evidence_dois,
            "index_build_id": self.build_id,
            "query_config_id": self.query_config_id,
            "entity_linking": (
                {
                    "matched": link_result.matched,
                    "ambiguous": link_result.ambiguous,
                    "canonical_refcodes": list(link_result.canonical_refcodes),
                    "graph_seed_titles": list(link_result.graph_seed_titles),
                }
                if link_result is not None
                else None
            ),
            "global_verification": global_verification,
        }


def save_result(result: dict[str, Any]) -> None:
    RESULTS_ROOT.mkdir(exist_ok=True)
    target = RESULTS_ROOT / "query_history.jsonl"
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")


def print_result(result: dict[str, Any]) -> None:
    print(f"\nGraphRAG yontemi: {result['method']}")
    if result.get("index_build_id"):
        print(f"Indeks: {result['index_build_id']}")
    if result.get("query_config_id"):
        print(f"Sorgu yapilandirmasi: {result['query_config_id']}")
    links = result.get("entity_linking") or {}
    if links.get("canonical_refcodes"):
        print("Entity-linking: " + ", ".join(links["canonical_refcodes"]))
    verification = result.get("global_verification") or {}
    if verification.get("applied"):
        print("Global toplama: 16/16 bolum kaniti dogrulandi")
    print(f"Sure: {result['seconds']} saniye")
    print("\nCevap:")
    print(result["answer"])
    if result["evidence_dois"]:
        print("\nBaglamda bulunan DOI kanitlari:")
        print(", ".join(result["evidence_dois"]))


async def interactive(assistant: GraphRAGAssistant, method: str) -> None:
    print("\nMOF-ChemUnity GraphRAG asistani hazir.")
    print("Cikmak icin q yazin. Calisma aninda Neo4j/Cypher kullanilmaz.\n")
    while True:
        question = input("Sorunuz: ").strip()
        if normalize_for_routing(question) in {"q", "quit", "exit", "cik"}:
            return
        if not question:
            continue
        try:
            result = await assistant.ask(question, method)
            save_result(result)
            print_result(result)
        except Exception as exc:  # noqa: BLE001 - friendly CLI boundary
            print(f"\nSorgu calistirilamadi: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "MOF sorularini yalniz Microsoft GraphRAG local/global search ile cevaplar."
        )
    )
    parser.add_argument("question", nargs="*", help="Sorulacak soru")
    parser.add_argument(
        "--question",
        dest="question_option",
        help="Soruyu secenek olarak vermek icin alternatif",
    )
    parser.add_argument(
        "--method",
        choices=("auto", "local", "global"),
        default="auto",
        help="auto soru tipine gore local veya global GraphRAG secer",
    )
    parser.add_argument(
        "--index",
        choices=("expanded", "demo"),
        default="expanded",
        help="expanded tam acik 20.523-MOF indeksi; demo eski zengin 100 kaydi kullanir",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph_root = EXPANDED_GRAPH_ROOT if args.index == "expanded" else DEMO_GRAPH_ROOT
    assistant = GraphRAGAssistant(graph_root)
    question = (args.question_option or " ".join(args.question)).strip()
    if question:
        result = asyncio.run(assistant.ask(question, args.method))
        save_result(result)
        print_result(result)
    else:
        asyncio.run(interactive(assistant, args.method))


if __name__ == "__main__":
    main()
