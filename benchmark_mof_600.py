"""Build and validate the frozen 600-question MOF trend benchmark.

The original 150 questions are preserved byte-for-byte at case level.  The
additional 450 cases are selected deterministically from the same frozen
MOF-ChemUnity sources and keep the original category proportions at 4x scale.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

import benchmark_mof_150 as base
from expanded_pipeline import DESCRIPTOR_GRAPH_FIELDS, GLOBAL_AGGREGATE_FIELDS, canonical_refcode


ROOT = Path(__file__).resolve().parent
BASE_JSON = ROOT / "data" / "mof_benchmark_150_v4.json"
OUTPUT_JSON = ROOT / "data" / "mof_benchmark_600_v1.json"
OUTPUT_MD = ROOT / "SORU_LISTESI_600.md"
OUTPUT_QUESTIONS_MD = ROOT / "SORULAR_600_SADECE.md"
VERSION = "mof-benchmark-600-v1"

CATEGORY_FACTOID = base.CATEGORY_FACTOID
CATEGORY_MULTIHOP = base.CATEGORY_MULTIHOP
CATEGORY_GLOBAL = base.CATEGORY_GLOBAL
CATEGORY_SEMANTIC = base.CATEGORY_SEMANTIC

EXPECTED_DISTRIBUTION = {
    CATEGORY_FACTOID: 152,
    CATEGORY_MULTIHOP: 180,
    CATEGORY_GLOBAL: 180,
    CATEGORY_SEMANTIC: 88,
}

DESCRIPTOR_AGGREGATE_FIELDS = [
    "Largest_included_sphere",
    "Largest_free_sphere",
    "ASA_m^2/g",
    "Density",
]


def stable_key(*parts: Any) -> str:
    material = "|".join(base.clean(part).casefold() for part in parts)
    return hashlib.sha256(f"{VERSION}|{material}".encode("utf-8")).hexdigest()


def source_case_ids(cases: Iterable[dict[str, Any]], prefix: str) -> int:
    return max(int(row["id"][1:]) for row in cases if row["id"].startswith(prefix))


def used_query_signatures(cases: Iterable[dict[str, Any]]) -> set[str]:
    return {
        json.dumps(row["query_plan"]["structured_query"], ensure_ascii=False, sort_keys=True)
        for row in cases
    }


def query_signature(spec: dict[str, Any]) -> str:
    return json.dumps(spec, ensure_ascii=False, sort_keys=True)


def first_doi(record: dict[str, Any]) -> str:
    references = record.get("references") or []
    return base.clean(references[0]) if references else ""


def add_factoid_cases(
    cases: list[dict[str, Any]],
    sources: dict[str, Any],
    alias_index: dict[str, dict[str, str]],
) -> None:
    next_id = source_case_ids(cases, "F") + 1
    signatures = used_query_signatures(cases)
    selected_refcodes: set[str] = set()

    # 30 new alias -> canonical CSD + DOI cases.
    alias_candidates = sorted(
        (
            row for row in alias_index.values()
            if base.is_distinct_alias(row["alias"])
            and query_signature({"operation": "alias_lookup", "alias": row["alias"]}) not in signatures
        ),
        key=lambda row: stable_key("factoid-alias", row["alias"], row["refcode"]),
    )
    for row in alias_candidates:
        if len([case for case in cases if case["id"].startswith("F")]) >= 68:
            break
        if row["refcode"] in selected_refcodes:
            continue
        spec = {"operation": "alias_lookup", "alias": row["alias"]}
        cases.append(
            base.case(
                f"F{next_id:03d}", CATEGORY_FACTOID, "alias_to_csd",
                f"'{row['alias']}' adı hangi kanonik CSD kaydına karşılık gelir? Kaynak DOI'yi de ver.",
                {"alias": row["alias"], "csd_refcode": row["refcode"], "doi": row["doi"]},
                source_tables=["aliases"], refcodes=[row["refcode"]], dois=[row["doi"]],
                structured_plan="Exact alias match -> ALIAS_OF -> canonical CSD; return DOI.",
                graphrag_method="local", structured_query=spec,
            )
        )
        signatures.add(query_signature(spec))
        selected_refcodes.add(row["refcode"])
        next_id += 1

    # 40 new computational property lookups.
    computational: pd.DataFrame = sources["computational"]
    field_cycle = list(base.FACTOID_COMPUTATIONAL_FIELDS)
    added = 0
    for round_index in range(20):
        for field in field_cycle:
            if added >= 40:
                break
            eligible = computational[
                computational[field].notna() & computational["DOI"].map(base.clean).ne("")
            ].copy()
            eligible["_order"] = eligible.apply(
                lambda row: stable_key("factoid-computational", round_index, field, row["refcode"]), axis=1
            )
            for _, row in eligible.sort_values("_order").iterrows():
                refcode = canonical_refcode(row["refcode"])
                spec = {"operation": "computational_lookup", "refcode": refcode, "fields": [field]}
                if query_signature(spec) in signatures or refcode in selected_refcodes:
                    continue
                numeric = pd.api.types.is_number(row[field])
                cases.append(
                    base.case(
                        f"F{next_id:03d}", CATEGORY_FACTOID, "computational_property",
                        f"CSD {refcode} kaydının hesaplamalı '{field}' değeri nedir? Kaynak DOI'yi ekle.",
                        {"csd_refcode": refcode, "property": field, "value": base.json_value(row[field]), "doi": base.clean(row["DOI"])},
                        source_tables=["computational_properties"], refcodes=[refcode], dois=[row["DOI"]],
                        structured_plan=f"MOF({refcode}) -> HAS_COMPUTATIONAL_PROFILE -> field {field}.",
                        graphrag_method="local", numeric_fields=["value"] if numeric else [], structured_query=spec,
                    )
                )
                signatures.add(query_signature(spec))
                selected_refcodes.add(refcode)
                next_id += 1
                added += 1
                break
        if added >= 40:
            break

    # 30 new geometric descriptor lookups.
    descriptors: pd.DataFrame = sources["descriptors"]
    added = 0
    for round_index in range(10):
        for field in DESCRIPTOR_GRAPH_FIELDS:
            if added >= 30:
                break
            eligible = descriptors[descriptors[field].notna()].copy()
            eligible["_order"] = eligible.apply(
                lambda row: stable_key("factoid-descriptor", round_index, field, row["refcode"]), axis=1
            )
            for _, row in eligible.sort_values("_order").iterrows():
                refcode = canonical_refcode(row["refcode"])
                spec = {"operation": "descriptor_lookup", "refcode": refcode, "fields": [field]}
                if query_signature(spec) in signatures or refcode in selected_refcodes:
                    continue
                cases.append(
                    base.case(
                        f"F{next_id:03d}", CATEGORY_FACTOID, "geometric_descriptor",
                        f"CSD {refcode} için geometrik descriptor '{field}' değerini ver.",
                        {"csd_refcode": refcode, "descriptor": field, "value": base.json_value(row[field])},
                        source_tables=["descriptors"], refcodes=[refcode],
                        structured_plan=f"MOF({refcode}) -> HAS_DESCRIPTOR_PROFILE -> field {field}.",
                        graphrag_method="local", numeric_fields=["value"], structured_query=spec,
                    )
                )
                signatures.add(query_signature(spec))
                selected_refcodes.add(refcode)
                next_id += 1
                added += 1
                break
        if added >= 30:
            break

    # 10 unambiguous water-stability observations.
    water: pd.DataFrame = sources["water"]
    unambiguous = (
        water.groupby("refcode").filter(lambda rows: rows["label"].nunique() == 1)
        .sort_values(["refcode", "doi"]).drop_duplicates("refcode").copy()
    )
    unambiguous["_order"] = unambiguous.apply(
        lambda row: stable_key("factoid-water", row["refcode"], row["doi"]), axis=1
    )
    added = 0
    for _, row in unambiguous.sort_values("_order").iterrows():
        if added >= 10:
            break
        refcode = canonical_refcode(row["refcode"])
        spec = {"operation": "water_lookup", "refcode": refcode}
        if query_signature(spec) in signatures or refcode in selected_refcodes:
            continue
        cases.append(
            base.case(
                f"F{next_id:03d}", CATEGORY_FACTOID, "water_stability",
                f"CSD {refcode} için yayımlanan su kararlılığı sınıfı ve kaynak DOI nedir?",
                {"csd_refcode": refcode, "water_stability": base.clean(row["label"]), "doi": base.clean(row["doi"])},
                source_tables=["water_facts"], refcodes=[refcode], dois=[row["doi"]], evidence=[row.get("evidence")],
                structured_plan=f"MOF({refcode}) -> HAS_WATER_STABILITY_OBSERVATION -> DOI.",
                graphrag_method="local", structured_query=spec,
            )
        )
        signatures.add(query_signature(spec))
        selected_refcodes.add(refcode)
        next_id += 1
        added += 1

    # Four additional rich-demo experimental properties.
    demo_records = sorted(sources["demo"], key=lambda row: stable_key("factoid-demo", row.get("refcode")))
    added = 0
    for record in demo_records:
        refcode = canonical_refcode(record.get("refcode"))
        if refcode in selected_refcodes:
            continue
        properties = [row for row in record.get("experimental_properties", []) if isinstance(row, dict) and base.clean(row.get("name"))]
        if not properties:
            continue
        prop = sorted(properties, key=lambda row: stable_key(refcode, row.get("name")))[0]
        name = base.clean(prop.get("name"))
        spec = {"operation": "demo_experimental_lookup", "refcode": refcode, "property": name}
        if query_signature(spec) in signatures:
            continue
        doi = base.clean(prop.get("reference")) or first_doi(record)
        cases.append(
            base.case(
                f"F{next_id:03d}", CATEGORY_FACTOID, "experimental_property",
                f"CSD {refcode} için deneysel '{name}' değerini, birimini, koşulunu ve DOI'yi ver.",
                {"csd_refcode": refcode, "property": name, "value": base.clean(prop.get("value")), "unit": base.clean(prop.get("units")), "condition": base.clean(prop.get("condition")), "doi": doi},
                source_tables=["demo.experimental_properties"], refcodes=[refcode], dois=[doi], evidence=[prop.get("justification")],
                structured_plan=f"MOF({refcode}) -> HAS_EXPERIMENTAL_PROPERTY({name}).",
                graphrag_method="local", structured_query=spec,
            )
        )
        signatures.add(query_signature(spec))
        selected_refcodes.add(refcode)
        next_id += 1
        added += 1
        if added >= 4:
            break


def add_multihop_cases(
    cases: list[dict[str, Any]],
    sources: dict[str, Any],
    alias_index: dict[str, dict[str, str]],
) -> None:
    next_id = source_case_ids(cases, "M") + 1
    signatures = used_query_signatures(cases)
    comp: pd.DataFrame = sources["computational"]
    comp_index = comp.set_index("refcode", drop=False)
    selected_refcodes: set[str] = set()

    # 45 alias -> two profile fields -> publication paths.
    pairs = list(itertools.combinations(GLOBAL_AGGREGATE_FIELDS, 2))
    alias_candidates = sorted(
        (row for row in alias_index.values() if base.is_distinct_alias(row["alias"]) and row["refcode"] in comp_index.index),
        key=lambda row: stable_key("multihop-alias-profile", row["alias"], row["refcode"]),
    )
    added = 0
    for pair in sorted(pairs, key=lambda value: stable_key("pair", *value)):
        for linked in alias_candidates:
            if added >= 45:
                break
            refcode = linked["refcode"]
            if refcode in selected_refcodes:
                continue
            row = comp_index.loc[refcode]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            if any(field not in row or pd.isna(row[field]) for field in pair) or not base.clean(row["DOI"]):
                continue
            spec = {"operation": "alias_computational_lookup", "alias": linked["alias"], "fields": list(pair)}
            if query_signature(spec) in signatures:
                continue
            cases.append(
                base.case(
                    f"M{next_id:03d}", CATEGORY_MULTIHOP, "alias_profile_publication",
                    f"'{linked['alias']}' adını kanonik CSD kaydına bağla; ardından '{pair[0]}' ve '{pair[1]}' değerleriyle kaynak DOI'yi ver.",
                    {"alias": linked["alias"], "csd_refcode": refcode, "property_1": pair[0], "value_1": base.json_value(row[pair[0]]), "property_2": pair[1], "value_2": base.json_value(row[pair[1]]), "doi": base.clean(row["DOI"])},
                    source_tables=["aliases", "computational_properties"], refcodes=[refcode], dois=[row["DOI"]],
                    structured_plan="Alias -> ALIAS_OF -> MOF -> HAS_COMPUTATIONAL_PROFILE -> REPORTED_IN.",
                    graphrag_method="local", numeric_fields=["value_1", "value_2"], structured_query=spec,
                )
            )
            signatures.add(query_signature(spec))
            selected_refcodes.add(refcode)
            next_id += 1
            added += 1
            break
        if added >= 45:
            break

    # 20 alias -> water observation -> publication paths.
    alias_rows = sources["aliases"].copy()
    alias_rows["_norm"] = alias_rows["alias"].map(base.normalize_text)
    alias_rows = alias_rows[alias_rows["_norm"].isin(alias_index)]
    water: pd.DataFrame = sources["water"]
    conflicts = water.groupby("refcode")["label"].nunique()
    joined = water.merge(alias_rows[["refcode", "alias"]], on="refcode", how="inner")
    joined = joined[joined["alias"].map(base.is_distinct_alias)]
    joined = joined[joined["refcode"].map(conflicts).eq(1)].drop_duplicates(["refcode", "alias"]).copy()
    joined["_order"] = joined.apply(lambda row: stable_key("multihop-water", row["alias"], row["refcode"]), axis=1)
    added = 0
    for _, row in joined.sort_values("_order").iterrows():
        if added >= 20:
            break
        refcode = canonical_refcode(row["refcode"])
        spec = {"operation": "alias_water_lookup", "alias": base.clean(row["alias"])}
        if query_signature(spec) in signatures or refcode in selected_refcodes:
            continue
        cases.append(
            base.case(
                f"M{next_id:03d}", CATEGORY_MULTIHOP, "alias_water_publication",
                f"'{base.clean(row['alias'])}' adının kanonik CSD eşleşmesini, su kararlılığı sınıfını ve gözlemin DOI'sini ver.",
                {"alias": base.clean(row["alias"]), "csd_refcode": refcode, "water_stability": base.clean(row["label"]), "doi": base.clean(row["doi"])},
                source_tables=["aliases", "water_facts"], refcodes=[refcode], dois=[row["doi"]], evidence=[row.get("evidence")],
                structured_plan="Alias -> ALIAS_OF -> MOF -> HAS_WATER_STABILITY_OBSERVATION -> DOI.",
                graphrag_method="local", structured_query=spec,
            )
        )
        signatures.add(query_signature(spec))
        selected_refcodes.add(refcode)
        next_id += 1
        added += 1

    # 30 relation/filter/ranking paths over common metals.
    top_metals = [base.clean(value) for value in comp["Metal types"].value_counts().head(20).index]
    candidates = sorted(
        itertools.product(top_metals, GLOBAL_AGGREGATE_FIELDS),
        key=lambda value: stable_key("multihop-filtered", *value),
    )
    added = 0
    for metal, field in candidates:
        if added >= 30:
            break
        spec = {"operation": "filtered_maximum", "filter_field": "Metal types", "filter_value": metal, "field": field}
        if query_signature(spec) in signatures:
            continue
        rows = comp[(comp["Metal types"].map(base.clean) == metal) & comp[field].notna()].copy()
        if rows.empty:
            continue
        numeric = pd.to_numeric(rows[field], errors="coerce")
        maximum = numeric.max()
        winners = rows[numeric.eq(maximum)].sort_values("refcode")
        refcodes = [canonical_refcode(value) for value in winners["refcode"]]
        dois = [base.clean(value) for value in winners["DOI"] if base.clean(value)]
        cases.append(
            base.case(
                f"M{next_id:03d}", CATEGORY_MULTIHOP, "filtered_extreme",
                f"'Metal types' alanı tam olarak {metal} olan MOF'lar arasında '{field}' değeri en yüksek kayıt hangisidir? Değeri ve DOI'yi ver.",
                {"metal": metal, "property": field, "maximum": base.json_value(maximum), "csd_refcodes": refcodes, "dois": dois},
                source_tables=["computational_properties"], refcodes=refcodes, dois=dois,
                structured_plan=f"Filter Metal types={metal} -> rank {field} DESC -> join publication.",
                graphrag_method="global", unordered_fields=["csd_refcodes", "dois"], numeric_fields=["maximum"], structured_query=spec,
            )
        )
        signatures.add(query_signature(spec))
        next_id += 1
        added += 1

    demo_records = sorted(sources["demo"], key=lambda row: stable_key("multihop-demo", row.get("refcode")))
    alias_by_refcode: dict[str, str] = {}
    for row in alias_index.values():
        if base.is_distinct_alias(row["alias"]):
            alias_by_refcode.setdefault(row["refcode"], row["alias"])

    # 20 synthesis paths.
    added = 0
    for record in demo_records:
        if added >= 20:
            break
        refcode = canonical_refcode(record.get("refcode"))
        synthesis = record.get("synthesis") or {}
        if not any(base.clean(synthesis.get(key)) for key in ("metal_precursor", "linker", "solvent", "temperature", "reaction_time")):
            continue
        identifier = alias_by_refcode.get(refcode, refcode)
        spec = {"operation": "demo_synthesis_lookup", "refcode": refcode, "identifier": identifier}
        if query_signature(spec) in signatures:
            continue
        doi = base.clean(synthesis.get("reference")) or first_doi(record)
        cases.append(
            base.case(
                f"M{next_id:03d}", CATEGORY_MULTIHOP, "alias_synthesis_publication",
                f"'{identifier}' için CSD kodu, metal öncülü, bağlayıcı, çözücü, sıcaklık, reaksiyon süresi ve DOI nedir?",
                {"alias": identifier, "csd_refcode": refcode, "metal_precursor": base.clean(synthesis.get("metal_precursor")), "linker": base.clean(synthesis.get("linker")), "solvent": base.clean(synthesis.get("solvent")), "temperature": base.clean(synthesis.get("temperature")), "reaction_time": base.clean(synthesis.get("reaction_time")), "doi": doi},
                source_tables=["aliases", "demo.synthesis"], refcodes=[refcode], dois=[doi], evidence=[synthesis.get("procedure")],
                structured_plan="Alias -> ALIAS_OF -> MOF -> HAS_SYNTHESIS -> REPORTED_IN.",
                graphrag_method="local", access_scope="hybrid", structured_query=spec,
            )
        )
        signatures.add(query_signature(spec))
        next_id += 1
        added += 1

    # 20 experimental-property + application paths.
    added = 0
    property_application_candidates: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for record in demo_records:
        refcode = canonical_refcode(record.get("refcode"))
        properties = [row for row in record.get("experimental_properties", []) if isinstance(row, dict) and base.clean(row.get("name"))]
        applications = [row for row in record.get("applications", []) if isinstance(row, dict) and base.clean(row.get("name"))]
        for prop, app in itertools.product(properties, applications):
            property_application_candidates.append(
                (stable_key("demo-property-application", refcode, prop.get("name"), app.get("name")), record, prop, app)
            )
    for _, record, prop, app in sorted(property_application_candidates, key=lambda item: item[0]):
        if added >= 20:
            break
        refcode = canonical_refcode(record.get("refcode"))
        identifier = alias_by_refcode.get(refcode, refcode)
        prop_name = base.clean(prop.get("name"))
        app_name = base.clean(app.get("name"))
        spec = {"operation": "demo_property_application_lookup", "refcode": refcode, "identifier": identifier, "property": prop_name, "application": app_name}
        if query_signature(spec) in signatures:
            continue
        doi = base.clean(app.get("reference")) or base.clean(prop.get("reference")) or first_doi(record)
        cases.append(
            base.case(
                f"M{next_id:03d}", CATEGORY_MULTIHOP, "experimental_property_application",
                f"'{identifier}' için deneysel '{prop_name}' bulgusunu ve '{app_name}' uygulama durumunu birlikte ver; CSD kodu ile DOI'yi ekle.",
                {"identifier": identifier, "csd_refcode": refcode, "property": prop_name, "value": base.clean(prop.get("value")), "unit": base.clean(prop.get("units")), "condition": base.clean(prop.get("condition")), "application": app_name, "status": base.clean(app.get("recommendation")), "doi": doi},
                source_tables=["demo.experimental_properties", "demo.applications"], refcodes=[refcode], dois=[doi], evidence=[prop.get("justification"), app.get("justification")],
                structured_plan="Identifier -> MOF -> experimental property + application -> publication.",
                graphrag_method="local", access_scope="hybrid", structured_query=spec,
            )
        )
        signatures.add(query_signature(spec))
        next_id += 1
        added += 1
    if added != 20:
        raise ValueError(f"Expected 20 property/application cases, got {added}")


def aggregate_answer(frame: pd.DataFrame, field: str, aggregate: str) -> dict[str, Any]:
    series = pd.to_numeric(frame[field], errors="coerce").dropna()
    value = {"maximum": series.max, "minimum": series.min, "mean": series.mean}[aggregate]()
    answer: dict[str, Any] = {"property": field, "operation": aggregate, "value": base.json_value(value)}
    if aggregate in {"maximum", "minimum"}:
        numeric = pd.to_numeric(frame[field], errors="coerce")
        answer["csd_refcodes"] = sorted(canonical_refcode(item) for item in frame.loc[numeric.eq(value), "refcode"])
    answer["n"] = int(series.count())
    return answer


def add_global_cases(cases: list[dict[str, Any]], sources: dict[str, Any]) -> None:
    next_id = source_case_ids(cases, "G") + 1
    signatures = used_query_signatures(cases)
    comp: pd.DataFrame = sources["computational"]
    descriptors: pd.DataFrame = sources["descriptors"]

    # 6 remaining computational + 12 descriptor min/max/mean facts.
    aggregate_specs: list[tuple[str, str, str]] = []
    for field in GLOBAL_AGGREGATE_FIELDS:
        for aggregate in ("maximum", "minimum", "mean"):
            spec = {"operation": "numeric_aggregate", "field": field, "aggregate": aggregate, "source": "computational"}
            legacy = {"operation": "numeric_aggregate", "field": field, "aggregate": aggregate}
            if query_signature(legacy) not in signatures:
                aggregate_specs.append(("computational", field, aggregate))
    for field in DESCRIPTOR_AGGREGATE_FIELDS:
        for aggregate in ("maximum", "minimum", "mean"):
            aggregate_specs.append(("descriptor", field, aggregate))
    if len(aggregate_specs) != 18:
        raise ValueError(f"Expected 18 new aggregate specs, got {len(aggregate_specs)}")
    operation_tr = {"maximum": "en yüksek", "minimum": "en düşük", "mean": "ortalama"}
    for source, field, aggregate in aggregate_specs:
        frame = comp if source == "computational" else descriptors
        answer = aggregate_answer(frame, field, aggregate)
        spec = {"operation": "numeric_aggregate", "field": field, "aggregate": aggregate, "source": source}
        question_prefix = "Hesaplamalı" if source == "computational" else "Geometrik descriptor"
        cases.append(
            base.case(
                f"G{next_id:03d}", CATEGORY_GLOBAL, "numeric_aggregate",
                f"Tüm kayıtlar içinde {question_prefix} '{field}' için {operation_tr[aggregate]} değer nedir? Kayıt sayısını" + (" ve bu değere sahip CSD kodlarını" if aggregate != "mean" else "") + " ver.",
                answer,
                source_tables=["computational_properties" if source == "computational" else "descriptors"],
                refcodes=answer.get("csd_refcodes", []), structured_plan=f"Aggregate {aggregate} over {source}.{field}.",
                graphrag_method="global", unordered_fields=["csd_refcodes"] if "csd_refcodes" in answer else [],
                numeric_fields=["value", "n"], structured_query=spec,
            )
        )
        signatures.add(query_signature(spec))
        next_id += 1

    # All 65 previously unused pairwise Pearson correlations.
    old_pair = frozenset(["Largest included sphere diameter (A)", "CO2 uptake at LP (mol/kg)"])
    pairs = [pair for pair in itertools.combinations(GLOBAL_AGGREGATE_FIELDS, 2) if frozenset(pair) != old_pair]
    if len(pairs) != 65:
        raise ValueError(f"Expected 65 new correlation pairs, got {len(pairs)}")
    for field_x, field_y in sorted(pairs, key=lambda value: stable_key("correlation", *value)):
        rows = comp[[field_x, field_y]].apply(pd.to_numeric, errors="coerce").dropna()
        value = rows.corr(method="pearson").iloc[0, 1]
        direction = "positive" if value > 0 else "negative" if value < 0 else "zero"
        spec = {"operation": "numeric_correlation", "fields": [field_x, field_y]}
        cases.append(
            base.case(
                f"G{next_id:03d}", CATEGORY_GLOBAL, "numeric_correlation",
                f"'{field_x}' ile '{field_y}' arasındaki Pearson korelasyonunun yönü, katsayısı ve ortak kayıt sayısı nedir?",
                {"direction": direction, "pearson_r": base.json_value(value), "n": int(len(rows))},
                source_tables=["computational_properties"],
                structured_plan=f"Pairwise complete rows -> Pearson({field_x}, {field_y}).",
                graphrag_method="global", numeric_fields=["pearson_r", "n"], structured_query=spec,
            )
        )
        signatures.add(query_signature(spec))
        next_id += 1

    # 52 additional common-metal filtered maxima.
    top_metals = [base.clean(value) for value in comp["Metal types"].value_counts().head(20).index]
    candidates = sorted(
        itertools.product(top_metals, GLOBAL_AGGREGATE_FIELDS),
        key=lambda value: stable_key("global-filtered", *value),
    )
    added = 0
    for metal, field in candidates:
        if added >= 52:
            break
        spec = {"operation": "filtered_maximum", "filter_field": "Metal types", "filter_value": metal, "field": field}
        if query_signature(spec) in signatures:
            continue
        rows = comp[(comp["Metal types"].map(base.clean) == metal) & comp[field].notna()].copy()
        if rows.empty:
            continue
        numeric = pd.to_numeric(rows[field], errors="coerce")
        maximum = numeric.max()
        winners = rows[numeric.eq(maximum)].sort_values("refcode")
        refcodes = [canonical_refcode(value) for value in winners["refcode"]]
        dois = [base.clean(value) for value in winners["DOI"] if base.clean(value)]
        cases.append(
            base.case(
                f"G{next_id:03d}", CATEGORY_GLOBAL, "filtered_extreme",
                f"'Metal types' alanı tam olarak {metal} olan kayıtların tamamında '{field}' için en yüksek değer nedir? CSD kodlarını ve DOI'leri ver.",
                {"metal": metal, "property": field, "maximum": base.json_value(maximum), "csd_refcodes": refcodes, "dois": dois},
                source_tables=["computational_properties"], refcodes=refcodes, dois=dois,
                structured_plan=f"Filter Metal types={metal} -> global maximum {field} -> publications.",
                graphrag_method="global", unordered_fields=["csd_refcodes", "dois"], numeric_fields=["maximum"], structured_query=spec,
            )
        )
        signatures.add(query_signature(spec))
        next_id += 1
        added += 1
    if added != 52:
        raise ValueError(f"Expected 52 filtered global cases, got {added}")


def sanitized_clue(text: Any, record: dict[str, Any]) -> str:
    clue = base.clean(text)
    forbidden = [canonical_refcode(record.get("refcode")), *[base.clean(value) for value in record.get("references", [])]]
    for token in forbidden:
        if token:
            clue = re.sub(re.escape(token), "", clue, flags=re.IGNORECASE)
    clue = re.sub(r"\s+", " ", clue).strip(" .;:-")
    if len(clue) > 340:
        clipped = clue[:340]
        clue = clipped.rsplit(" ", 1)[0] + "…"
    return clue


def semantic_evidence_candidates(record: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for row in record.get("experimental_properties", []):
        if isinstance(row, dict):
            values.append(base.clean(row.get("justification")))
    for row in record.get("applications", []):
        if isinstance(row, dict):
            values.append(base.clean(row.get("justification")))
    synthesis = record.get("synthesis") or {}
    values.append(base.clean(synthesis.get("procedure")))
    return [value for value in values if len(value) >= 60]


def add_semantic_cases(cases: list[dict[str, Any]], sources: dict[str, Any]) -> None:
    next_id = source_case_ids(cases, "S") + 1
    used_refcodes = {
        row["expected"].get("csd_refcode")
        for row in cases if row["category"] == CATEGORY_SEMANTIC
    }
    candidates: list[tuple[str, dict[str, Any], str]] = []
    for record in sources["demo"]:
        refcode = canonical_refcode(record.get("refcode"))
        if refcode in used_refcodes or not first_doi(record):
            continue
        clues = semantic_evidence_candidates(record)
        if not clues:
            continue
        evidence = max(clues, key=len)
        clue = sanitized_clue(evidence, record)
        if len(clue) < 50:
            continue
        candidates.append((stable_key("semantic", refcode, clue), record, evidence))
    candidates.sort(key=lambda item: item[0])
    if len(candidates) < 66:
        raise ValueError(f"Only {len(candidates)} unused semantic candidates are available")
    templates = [
        "Yayın kanıtında şu bulguyla tanımlanan MOF hangisidir: {clue}? CSD kodunu ve kaynak DOI'yi ver.",
        "Literatürde aşağıdaki açıklamanın ait olduğu yapı hangisidir: {clue}? Kanonik CSD kaydı ile DOI'yi ver.",
        "Bu yayın açıklaması hangi MOF'u işaret eder: {clue}? CSD refcode ve DOI ile cevapla.",
    ]
    for offset, (_, record, evidence) in enumerate(candidates[:66]):
        refcode = canonical_refcode(record.get("refcode"))
        doi = first_doi(record)
        clue = sanitized_clue(evidence, record)
        question = templates[offset % len(templates)].format(clue=clue)
        cases.append(
            base.case(
                f"S{next_id:03d}", CATEGORY_SEMANTIC, "literature_evidence_identification",
                question, {"csd_refcode": refcode, "doi": doi},
                source_tables=["demo.experimental_properties", "demo.applications", "demo.synthesis"],
                refcodes=[refcode], dois=[doi], evidence=[evidence],
                structured_plan="Semantic literature evidence -> canonical MOF -> publication DOI.",
                graphrag_method="local", access_scope="text_only",
                structured_query={"operation": "no_structured_match"},
            )
        )
        next_id += 1


def build_payload() -> dict[str, Any]:
    sources = base.load_sources()
    alias_index = base.unique_alias_index(sources["aliases"])
    original = json.loads(BASE_JSON.read_text(encoding="utf-8"))
    cases = copy.deepcopy(original["cases"])

    add_factoid_cases(cases, sources, alias_index)
    add_multihop_cases(cases, sources, alias_index)
    add_global_cases(cases, sources)
    add_semantic_cases(cases, sources)

    source_manifest = [
        {
            "name": name,
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": base.sha256_file(path),
        }
        for name, path in sorted(sources["paths"].items())
    ]
    payload = {
        "version": VERSION,
        "status": "frozen_trend_test_set",
        "language": "tr",
        "question_count": len(cases),
        "base_benchmark": {
            "path": str(BASE_JSON.relative_to(ROOT)).replace("\\", "/"),
            "version": original["version"],
            "cases_sha256": original["cases_sha256"],
            "preserved_case_count": len(original["cases"]),
        },
        "distribution": dict(Counter(row["category"] for row in cases)),
        "access_scope_distribution": dict(Counter(row["access_scope"] for row in cases)),
        "data_scope": {
            "canonical_mofs": int(sources["mofs"]["refcode"].nunique()),
            "computational_profiles": int(sources["computational"]["refcode"].nunique()),
            "descriptor_profiles": int(sources["descriptors"]["refcode"].nunique()),
            "water_observations": int(len(sources["water"])),
            "rich_demo_records": int(len(sources["demo"])),
        },
        "research_design": {
            **original["research_design"],
            "trend_sample_sizes": [30, 50, 100, 150, 250, 350, 500, 600],
            "trend_sampling": "repeated stratified subsampling over one frozen 600-case live run",
            "original_150_cases_preserved": True,
            "evaluation_frozen_before_600_case_run": True,
        },
        "sources": source_manifest,
        "cases_sha256": base.canonical_json_sha256(cases),
        "cases": cases,
    }
    validate_payload(payload, original)
    return payload


def validate_payload(payload: dict[str, Any], original: dict[str, Any] | None = None) -> dict[str, Any]:
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) != 600:
        raise ValueError(f"Expected exactly 600 cases, got {len(cases) if isinstance(cases, list) else type(cases)}")
    distribution = Counter(row["category"] for row in cases)
    if distribution != Counter(EXPECTED_DISTRIBUTION):
        raise ValueError(f"Wrong category distribution: {distribution}")
    ids = [row["id"] for row in cases]
    questions = [base.normalize_text(row["question"]) for row in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs")
    if len(questions) != len(set(questions)):
        raise ValueError("Duplicate normalized questions")
    if any(not row.get("expected") for row in cases):
        raise ValueError("Every case must have a non-empty expected answer")
    if any(not row.get("query_plan", {}).get("structured_query") for row in cases):
        raise ValueError("Every case must declare a structured control query")
    original = original or json.loads(BASE_JSON.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in cases}
    for row in original["cases"]:
        if by_id.get(row["id"]) != row:
            raise ValueError(f"Original case changed: {row['id']}")
    expected_hash = base.canonical_json_sha256(cases)
    if payload.get("cases_sha256") != expected_hash:
        raise ValueError("cases_sha256 mismatch")
    return {
        "question_count": len(cases),
        "distribution": dict(distribution),
        "access_scope_distribution": dict(Counter(row["access_scope"] for row in cases)),
        "cases_sha256": expected_hash,
    }


def write_markdown(payload: dict[str, Any], path: Path, *, include_answers: bool) -> None:
    titles = {
        CATEGORY_FACTOID: "Doğrudan özellik / nokta arama",
        CATEGORY_MULTIHOP: "Çok aşamalı / ilişkisel arama",
        CATEGORY_GLOBAL: "Küresel / trend",
        CATEGORY_SEMANTIC: "Anlamsal / yayın metni",
    }
    lines = [
        "# 600 Soruluk MOF Trend Benchmarkı",
        "",
        f"- Sürüm: `{payload['version']}`",
        f"- Soru sayısı: {payload['question_count']}",
        f"- Vaka hash'i: `{payload['cases_sha256']}`",
        "- İlk 150 soru değiştirilmeden korunmuştur.",
        "",
        "| Kategori | Soru |",
        "|---|---:|",
    ]
    for category, count in EXPECTED_DISTRIBUTION.items():
        lines.append(f"| {titles[category]} | {count} |")
    lines.append("")
    for category in EXPECTED_DISTRIBUTION:
        lines.extend([f"## {titles[category]}", ""])
        for row in [item for item in payload["cases"] if item["category"] == category]:
            lines.append(f"### {row['id']} — {row['subcategory']}")
            lines.append("")
            lines.append(row["question"])
            lines.append("")
            if include_answers:
                lines.append("```json")
                lines.append(json.dumps(row["expected"], ensure_ascii=False, indent=2))
                lines.append("```")
                lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def generate() -> dict[str, Any]:
    payload = build_payload()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(payload, OUTPUT_MD, include_answers=True)
    write_markdown(payload, OUTPUT_QUESTIONS_MD, include_answers=False)
    return payload


def validate_file(path: Path = OUTPUT_JSON) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return validate_payload(payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "validate"), nargs="?", default="generate")
    parser.add_argument("--path", type=Path, default=OUTPUT_JSON)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = generate() if args.command == "generate" else validate_file(args.path)
    print(json.dumps({
        "path": str(OUTPUT_JSON if args.command == "generate" else args.path),
        "question_count": payload.get("question_count"),
        "distribution": payload.get("distribution"),
        "access_scope_distribution": payload.get("access_scope_distribution"),
        "cases_sha256": payload.get("cases_sha256"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
