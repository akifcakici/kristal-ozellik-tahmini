"""Build and validate the frozen 1,100-question MOF diversity benchmark.

The completed 600-case benchmark is preserved case-for-case.  Five hundred
new cases add deliberately different reasoning styles instead of paraphrasing
the old questions: local comparisons and thresholds, cross-table joins,
pairwise material comparisons, grouped corpus summaries, ranges, coverage
comparisons, and cross-evidence literature synthesis.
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
from typing import Any, Iterable, Mapping

import pandas as pd

import benchmark_mof_150 as base
import benchmark_mof_600 as previous
from expanded_pipeline import DESCRIPTOR_GRAPH_FIELDS, GLOBAL_AGGREGATE_FIELDS, canonical_refcode


ROOT = Path(__file__).resolve().parent
BASE_JSON = ROOT / "data" / "mof_benchmark_600_v1.json"
OUTPUT_JSON = ROOT / "data" / "mof_benchmark_1100_v1.json"
OUTPUT_MD = ROOT / "SORU_LISTESI_1100.md"
OUTPUT_QUESTIONS_MD = ROOT / "SORULAR_1100_SADECE.md"
VERSION = "mof-benchmark-1100-v1"

CATEGORY_FACTOID = base.CATEGORY_FACTOID
CATEGORY_MULTIHOP = base.CATEGORY_MULTIHOP
CATEGORY_GLOBAL = base.CATEGORY_GLOBAL
CATEGORY_SEMANTIC = base.CATEGORY_SEMANTIC

EXPECTED_DISTRIBUTION = {
    CATEGORY_FACTOID: 279,
    CATEGORY_MULTIHOP: 330,
    CATEGORY_GLOBAL: 330,
    CATEGORY_SEMANTIC: 161,
}
EXPECTED_ACCESS_DISTRIBUTION = {
    "structured": 854,
    "hybrid": 85,
    "text_only": 161,
}
EXPECTED_NEW_STYLES = {
    "local_computational_comparison": 50,
    "descriptor_threshold_decision": 37,
    "alias_descriptor_path": 40,
    "alias_cross_profile_join": 50,
    "pairwise_mof_comparison": 40,
    "water_property_join": 30,
    "synthesis_property_join": 30,
    "group_numeric_mean": 64,
    "group_numeric_maximum": 50,
    "numeric_range": 16,
    "coverage_comparison": 20,
    "literature_clue_to_other_property": 25,
    "application_clue_to_synthesis": 18,
    "synthesis_clue_to_property": 30,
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


def case_number(cases: Iterable[Mapping[str, Any]], prefix: str) -> int:
    return max(int(str(row["id"])[1:]) for row in cases if str(row["id"]).startswith(prefix))


def first_doi(record: Mapping[str, Any]) -> str:
    references = record.get("references") or []
    return base.clean(references[0]) if references else ""


def signatures(cases: Iterable[Mapping[str, Any]]) -> set[str]:
    return {
        json.dumps(row["query_plan"]["structured_query"], ensure_ascii=False, sort_keys=True)
        for row in cases
    }


def signature(spec: Mapping[str, Any]) -> str:
    return json.dumps(spec, ensure_ascii=False, sort_keys=True)


def relation(left: float, right: float) -> str:
    return "above" if left > right else "below" if left < right else "equal"


def sanitized_clue(text: Any, record: Mapping[str, Any]) -> str:
    clue = base.clean(text)
    forbidden = [canonical_refcode(record.get("refcode")), *[base.clean(value) for value in record.get("references", [])]]
    for token in forbidden:
        if token:
            clue = re.sub(re.escape(token), "", clue, flags=re.IGNORECASE)
    clue = re.sub(r"\s+", " ", clue).strip(" .;:-")
    if len(clue) > 360:
        clue = clue[:360].rsplit(" ", 1)[0] + "…"
    return clue


def add_factoid_cases(
    cases: list[dict[str, Any]],
    sources: Mapping[str, Any],
    alias_index: Mapping[str, Mapping[str, str]],
) -> None:
    next_id = case_number(cases, "F") + 1
    used = signatures(cases)
    comp: pd.DataFrame = sources["computational"]
    descriptors: pd.DataFrame = sources["descriptors"]
    comp_index = comp.sort_values(["refcode", "DOI"]).drop_duplicates("refcode").set_index("refcode", drop=False)
    descriptor_index = descriptors.sort_values("refcode").drop_duplicates("refcode").set_index("refcode", drop=False)
    selected: set[str] = set()

    # One MOF, two computational fields, plus an explicit comparison decision.
    added = 0
    pairs = sorted(itertools.combinations(GLOBAL_AGGREGATE_FIELDS, 2), key=lambda pair: stable_key("local-pair", *pair))
    for field_1, field_2 in pairs:
        eligible = comp[comp[field_1].notna() & comp[field_2].notna() & comp["DOI"].map(base.clean).ne("")].copy()
        eligible["_order"] = eligible["refcode"].map(lambda value: stable_key("local-pair-row", field_1, field_2, value))
        for _, row in eligible.sort_values("_order").iterrows():
            refcode = canonical_refcode(row["refcode"])
            if refcode in selected:
                continue
            value_1 = float(row[field_1])
            value_2 = float(row[field_2])
            if value_1 == value_2:
                continue
            spec = {"operation": "local_computational_comparison", "refcode": refcode, "fields": [field_1, field_2]}
            if signature(spec) in used:
                continue
            cases.append(base.case(
                f"F{next_id:03d}", CATEGORY_FACTOID, "local_computational_comparison",
                f"CSD {refcode} için '{field_1}' ve '{field_2}' değerlerini karşılaştır. İki değeri ve hangisinin sayısal olarak daha büyük olduğunu DOI ile ver.",
                {
                    "csd_refcode": refcode,
                    "property_1": field_1,
                    "value_1": base.json_value(row[field_1]),
                    "property_2": field_2,
                    "value_2": base.json_value(row[field_2]),
                    "larger_property": field_1 if value_1 > value_2 else field_2,
                    "doi": base.clean(row["DOI"]),
                },
                source_tables=["computational_properties"], refcodes=[refcode], dois=[row["DOI"]],
                structured_plan="MOF -> computational profile -> compare two numeric properties.",
                graphrag_method="local", numeric_fields=["value_1", "value_2"], structured_query=spec,
            ))
            used.add(signature(spec)); selected.add(refcode); next_id += 1; added += 1
            break
        if added == 50:
            break
    if added != 50:
        raise ValueError(f"Expected 50 local comparisons, got {added}")

    # Descriptor value compared with a corpus-derived, frozen median threshold.
    added = 0
    descriptor_fields = list(DESCRIPTOR_GRAPH_FIELDS)
    for round_index in range(4):
        for field in descriptor_fields:
            if added == 37:
                break
            numeric = pd.to_numeric(descriptors[field], errors="coerce")
            threshold = float(numeric.dropna().median())
            eligible = descriptors[numeric.notna() & numeric.ne(threshold)].copy()
            eligible["_order"] = eligible["refcode"].map(lambda value: stable_key("descriptor-threshold", round_index, field, value))
            for _, row in eligible.sort_values("_order").iterrows():
                refcode = canonical_refcode(row["refcode"])
                if refcode in selected:
                    continue
                value = float(row[field])
                spec = {"operation": "descriptor_threshold_decision", "refcode": refcode, "field": field, "threshold": threshold}
                cases.append(base.case(
                    f"F{next_id:03d}", CATEGORY_FACTOID, "descriptor_threshold_decision",
                    f"CSD {refcode} için descriptor '{field}' değeri {threshold:.12g} eşiğinin üstünde mi, altında mı? Gerçek değeri ve ilişkiyi ver.",
                    {"csd_refcode": refcode, "descriptor": field, "value": base.json_value(row[field]), "threshold": threshold, "relation": relation(value, threshold)},
                    source_tables=["descriptors"], refcodes=[refcode],
                    structured_plan="MOF -> descriptor profile -> compare value with declared threshold.",
                    graphrag_method="local", numeric_fields=["value", "threshold"], structured_query=spec,
                ))
                used.add(signature(spec)); selected.add(refcode); next_id += 1; added += 1
                break
        if added == 37:
            break
    if added != 37:
        raise ValueError(f"Expected 37 descriptor threshold cases, got {added}")

    # Alias -> canonical entity -> descriptor profile path.
    added = 0
    candidates = sorted(
        (row for row in alias_index.values() if base.is_distinct_alias(row["alias"]) and row["refcode"] in descriptor_index.index),
        key=lambda row: stable_key("alias-descriptor", row["alias"], row["refcode"]),
    )
    for linked in candidates:
        if added == 40:
            break
        refcode = linked["refcode"]
        if refcode in selected:
            continue
        row = descriptor_index.loc[refcode]
        available = [field for field in DESCRIPTOR_GRAPH_FIELDS if field in row and pd.notna(row[field])]
        if not available:
            continue
        field = sorted(available, key=lambda value: stable_key("alias-descriptor-field", linked["alias"], value))[0]
        spec = {"operation": "alias_descriptor_path", "alias": linked["alias"], "field": field}
        cases.append(base.case(
            f"F{next_id:03d}", CATEGORY_FACTOID, "alias_descriptor_path",
            f"'{linked['alias']}' takma adından kanonik MOF'a giderek '{field}' descriptor değerini ve CSD kodunu ver.",
            {"alias": linked["alias"], "csd_refcode": refcode, "descriptor": field, "value": base.json_value(row[field])},
            source_tables=["aliases", "descriptors"], refcodes=[refcode], dois=[linked["doi"]],
            structured_plan="Alias -> canonical MOF -> descriptor profile.",
            graphrag_method="local", numeric_fields=["value"], structured_query=spec,
        ))
        used.add(signature(spec)); selected.add(refcode); next_id += 1; added += 1
    if added != 40:
        raise ValueError(f"Expected 40 alias descriptor paths, got {added}")


def add_multihop_cases(
    cases: list[dict[str, Any]],
    sources: Mapping[str, Any],
    alias_index: Mapping[str, Mapping[str, str]],
) -> None:
    next_id = case_number(cases, "M") + 1
    comp: pd.DataFrame = sources["computational"]
    descriptors: pd.DataFrame = sources["descriptors"]
    water: pd.DataFrame = sources["water"]
    comp_index = comp.sort_values(["refcode", "DOI"]).drop_duplicates("refcode").set_index("refcode", drop=False)
    descriptor_index = descriptors.sort_values("refcode").drop_duplicates("refcode").set_index("refcode", drop=False)
    selected: set[str] = set()

    # Alias path crossing computational and descriptor profiles.
    added = 0
    candidates = sorted(
        (row for row in alias_index.values() if base.is_distinct_alias(row["alias"]) and row["refcode"] in comp_index.index and row["refcode"] in descriptor_index.index),
        key=lambda row: stable_key("cross-profile", row["alias"], row["refcode"]),
    )
    for linked in candidates:
        if added == 50:
            break
        refcode = linked["refcode"]
        if refcode in selected:
            continue
        comp_row = comp_index.loc[refcode]
        desc_row = descriptor_index.loc[refcode]
        comp_fields = [field for field in GLOBAL_AGGREGATE_FIELDS if pd.notna(comp_row.get(field))]
        desc_fields = [field for field in DESCRIPTOR_GRAPH_FIELDS if pd.notna(desc_row.get(field))]
        if not comp_fields or not desc_fields:
            continue
        comp_field = sorted(comp_fields, key=lambda value: stable_key("cross-comp", linked["alias"], value))[0]
        desc_field = sorted(desc_fields, key=lambda value: stable_key("cross-desc", linked["alias"], value))[0]
        spec = {"operation": "alias_cross_profile_join", "alias": linked["alias"], "computational_field": comp_field, "descriptor_field": desc_field}
        cases.append(base.case(
            f"M{next_id:03d}", CATEGORY_MULTIHOP, "alias_cross_profile_join",
            f"'{linked['alias']}' için kanonik CSD kodunu bul; hesaplamalı '{comp_field}' ile descriptor '{desc_field}' değerlerini ve DOI'yi birlikte ver.",
            {
                "alias": linked["alias"], "csd_refcode": refcode,
                "computational_property": comp_field, "computational_value": base.json_value(comp_row[comp_field]),
                "descriptor": desc_field, "descriptor_value": base.json_value(desc_row[desc_field]),
                "doi": base.clean(comp_row["DOI"]) or linked["doi"],
            },
            source_tables=["aliases", "computational_properties", "descriptors"], refcodes=[refcode], dois=[comp_row["DOI"], linked["doi"]],
            structured_plan="Alias -> MOF -> computational profile + descriptor profile -> publication.",
            graphrag_method="local", numeric_fields=["computational_value", "descriptor_value"], structured_query=spec,
        ))
        selected.add(refcode); next_id += 1; added += 1
    if added != 50:
        raise ValueError(f"Expected 50 cross-profile joins, got {added}")

    # Compare the same property across two explicitly named MOFs.
    added = 0
    for field in sorted(GLOBAL_AGGREGATE_FIELDS, key=lambda value: stable_key("pair-field", value)):
        eligible = comp[comp[field].notna() & comp["DOI"].map(base.clean).ne("")].copy()
        eligible["_order"] = eligible["refcode"].map(lambda value: stable_key("pair-row", field, value))
        rows = list(eligible.sort_values("_order").head(100).iterrows())
        for pair_index in range(0, len(rows) - 1, 2):
            if added == 40:
                break
            left = rows[pair_index][1]; right = rows[pair_index + 1][1]
            ref_1 = canonical_refcode(left["refcode"]); ref_2 = canonical_refcode(right["refcode"])
            value_1 = float(left[field]); value_2 = float(right[field])
            if value_1 == value_2 or ref_1 in selected or ref_2 in selected:
                continue
            spec = {"operation": "pairwise_mof_comparison", "refcodes": [ref_1, ref_2], "field": field}
            cases.append(base.case(
                f"M{next_id:03d}", CATEGORY_MULTIHOP, "pairwise_mof_comparison",
                f"CSD {ref_1} ile CSD {ref_2} kayıtlarını '{field}' bakımından karşılaştır. İki değeri, daha yüksek olan CSD kodunu ve mutlak farkı ver.",
                {
                    "refcode_1": ref_1, "refcode_2": ref_2, "property": field,
                    "value_1": base.json_value(left[field]), "value_2": base.json_value(right[field]),
                    "higher_refcode": ref_1 if value_1 > value_2 else ref_2,
                    "absolute_difference": abs(value_1 - value_2),
                },
                source_tables=["computational_properties"], refcodes=[ref_1, ref_2], dois=[left["DOI"], right["DOI"]],
                structured_plan="Two MOFs -> same computational field -> pairwise comparison.",
                graphrag_method="local", numeric_fields=["value_1", "value_2", "absolute_difference"], structured_query=spec,
            ))
            selected.update([ref_1, ref_2]); next_id += 1; added += 1
        if added == 40:
            break
    if added != 40:
        raise ValueError(f"Expected 40 pairwise comparisons, got {added}")

    # Water observation joined to a computational profile.
    added = 0
    unambiguous = water.groupby("refcode").filter(lambda rows: rows["label"].nunique() == 1).sort_values(["refcode", "doi"]).drop_duplicates("refcode").copy()
    unambiguous["_order"] = unambiguous["refcode"].map(lambda value: stable_key("water-property", value))
    for _, water_row in unambiguous.sort_values("_order").iterrows():
        if added == 30:
            break
        refcode = canonical_refcode(water_row["refcode"])
        if refcode in selected or refcode not in comp_index.index:
            continue
        comp_row = comp_index.loc[refcode]
        fields = [field for field in GLOBAL_AGGREGATE_FIELDS if pd.notna(comp_row.get(field))]
        if not fields:
            continue
        field = sorted(fields, key=lambda value: stable_key("water-property-field", refcode, value))[0]
        spec = {"operation": "water_property_join", "refcode": refcode, "field": field}
        cases.append(base.case(
            f"M{next_id:03d}", CATEGORY_MULTIHOP, "water_property_join",
            f"CSD {refcode} kaydının yayımlanan su kararlılığı sınıfını, hesaplamalı '{field}' değerini ve her iki kaynak DOI'sini birlikte ver.",
            {
                "csd_refcode": refcode, "water_stability": base.clean(water_row["label"]),
                "property": field, "value": base.json_value(comp_row[field]),
                "water_doi": base.clean(water_row["doi"]), "property_doi": base.clean(comp_row["DOI"]),
            },
            source_tables=["water_facts", "computational_properties"], refcodes=[refcode], dois=[water_row["doi"], comp_row["DOI"]], evidence=[water_row.get("evidence")],
            structured_plan="MOF -> water observation + computational profile -> two publications.",
            graphrag_method="local", numeric_fields=["value"], structured_query=spec,
        ))
        selected.add(refcode); next_id += 1; added += 1
    if added != 30:
        raise ValueError(f"Expected 30 water/property joins, got {added}")

    # Rich graph join between synthesis and an experimental observation.
    candidates: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    for record in sources["demo"]:
        synthesis = record.get("synthesis") or {}
        properties = [row for row in record.get("experimental_properties", []) if isinstance(row, Mapping) and base.clean(row.get("name"))]
        if not properties or not all(base.clean(synthesis.get(key)) for key in ("metal_precursor", "linker", "solvent")):
            continue
        prop = sorted(properties, key=lambda row: stable_key("join-property", record.get("refcode"), row.get("name")))[0]
        candidates.append((stable_key("synthesis-property", record.get("refcode")), record, prop))
    added = 0
    for _, record, prop in sorted(candidates):
        if added == 30:
            break
        refcode = canonical_refcode(record.get("refcode")); synthesis = record.get("synthesis") or {}
        doi = base.clean(prop.get("reference")) or base.clean(synthesis.get("reference")) or first_doi(record)
        spec = {"operation": "synthesis_property_join", "refcode": refcode, "property": base.clean(prop.get("name"))}
        cases.append(base.case(
            f"M{next_id:03d}", CATEGORY_MULTIHOP, "synthesis_property_join",
            f"CSD {refcode} için sentezdeki metal öncülü, bağlayıcı ve çözücüyü; deneysel '{base.clean(prop.get('name'))}' sonucu ve DOI ile birleştir.",
            {
                "csd_refcode": refcode, "metal_precursor": base.clean(synthesis.get("metal_precursor")),
                "linker": base.clean(synthesis.get("linker")), "solvent": base.clean(synthesis.get("solvent")),
                "property": base.clean(prop.get("name")), "value": base.clean(prop.get("value")),
                "unit": base.clean(prop.get("units")), "doi": doi,
            },
            source_tables=["demo.synthesis", "demo.experimental_properties"], refcodes=[refcode], dois=[doi], evidence=[synthesis.get("procedure"), prop.get("justification")],
            structured_plan="MOF -> synthesis observation + experimental property -> publication.",
            graphrag_method="local", access_scope="hybrid", structured_query=spec,
        ))
        next_id += 1; added += 1
    if added != 30:
        raise ValueError(f"Expected 30 synthesis/property joins, got {added}")


def group_answer(frame: pd.DataFrame, group_field: str, group_value: str, field: str, operation: str) -> dict[str, Any]:
    rows = frame[frame[group_field].map(base.clean).eq(group_value)].copy()
    numeric = pd.to_numeric(rows[field], errors="coerce")
    valid = rows[numeric.notna()].copy()
    values = numeric[numeric.notna()]
    if operation == "mean":
        return {"group_field": group_field, "group_value": group_value, "property": field, "mean": base.json_value(values.mean()), "n": int(len(values))}
    maximum = values.max()
    winners = valid[pd.to_numeric(valid[field], errors="coerce").eq(maximum)].sort_values("refcode")
    return {
        "group_field": group_field, "group_value": group_value, "property": field,
        "maximum": base.json_value(maximum),
        "csd_refcodes": [canonical_refcode(value) for value in winners["refcode"]],
        "dois": [base.clean(value) for value in winners["DOI"] if base.clean(value)],
    }


def add_global_cases(cases: list[dict[str, Any]], sources: Mapping[str, Any]) -> None:
    next_id = case_number(cases, "G") + 1
    comp: pd.DataFrame = sources["computational"]
    descriptors: pd.DataFrame = sources["descriptors"]
    top_metals = [base.clean(value) for value in comp["Metal types"].map(base.clean).replace("", pd.NA).dropna().value_counts().head(20).index]
    combinations = sorted(itertools.product(top_metals, GLOBAL_AGGREGATE_FIELDS), key=lambda pair: stable_key("group-combination", *pair))

    # Group-specific means over report-available sufficient statistics.
    added = 0
    for metal, field in combinations:
        if added == 64:
            break
        answer = group_answer(comp, "Metal types", metal, field, "mean")
        if not answer["n"]:
            continue
        spec = {"operation": "group_numeric_mean", "group_field": "Metal types", "group_value": metal, "field": field}
        cases.append(base.case(
            f"G{next_id:03d}", CATEGORY_GLOBAL, "group_numeric_mean",
            f"'Metal types' grubunda değeri '{metal}' olan kayıtların '{field}' ortalaması ve bu ortalamaya giren kayıt sayısı nedir?",
            answer,
            source_tables=["computational_properties"], structured_plan="Group by Metal types -> mean and count.",
            graphrag_method="global", numeric_fields=["mean", "n"], structured_query=spec,
        ))
        next_id += 1; added += 1
    if added != 64:
        raise ValueError(f"Expected 64 group means, got {added}")

    # Same grouping, but winner/ranking questions rather than exact-filter phrasing.
    added = 0
    for metal, field in reversed(combinations):
        if added == 50:
            break
        answer = group_answer(comp, "Metal types", metal, field, "maximum")
        if not answer["csd_refcodes"]:
            continue
        spec = {"operation": "group_numeric_maximum", "group_field": "Metal types", "group_value": metal, "field": field}
        cases.append(base.case(
            f"G{next_id:03d}", CATEGORY_GLOBAL, "group_numeric_maximum",
            f"'Metal types' grubunda değeri '{metal}' olan MOF kayıtları arasında '{field}' açısından lider kayıt hangisidir? En yüksek değeri, CSD kodlarını ve DOI'leri ver.",
            answer,
            source_tables=["computational_properties"], refcodes=answer["csd_refcodes"], dois=answer["dois"],
            structured_plan="Group by Metal types -> maximum -> winning MOFs and publications.",
            graphrag_method="global", unordered_fields=["csd_refcodes", "dois"], numeric_fields=["maximum"], structured_query=spec,
        ))
        next_id += 1; added += 1
    if added != 50:
        raise ValueError(f"Expected 50 group maxima, got {added}")

    # Whole-corpus numeric ranges for computational and descriptor fields.
    range_specs = [("computational", field) for field in GLOBAL_AGGREGATE_FIELDS] + [("descriptor", field) for field in DESCRIPTOR_AGGREGATE_FIELDS]
    for source, field in sorted(range_specs, key=lambda item: stable_key("range", *item)):
        frame = comp if source == "computational" else descriptors
        values = pd.to_numeric(frame[field], errors="coerce").dropna()
        minimum = float(values.min()); maximum = float(values.max())
        answer = {"property": field, "minimum": minimum, "maximum": maximum, "range": maximum - minimum, "n": int(len(values))}
        spec = {"operation": "numeric_range", "source": source, "field": field}
        source_label = "hesaplamalı" if source == "computational" else "descriptor"
        cases.append(base.case(
            f"G{next_id:03d}", CATEGORY_GLOBAL, "numeric_range",
            f"Tüm {source_label} kayıtlarda '{field}' dağılımının aralığı nedir? En düşük, en yüksek, fark ve geçerli kayıt sayısını ver.",
            answer,
            source_tables=["computational_properties" if source == "computational" else "descriptors"],
            structured_plan="Global min/max/count -> numeric range.", graphrag_method="global",
            numeric_fields=["minimum", "maximum", "range", "n"], structured_query=spec,
        ))
        next_id += 1

    # Compare non-null coverage, not values with incompatible physical units.
    pairs = sorted(itertools.combinations(GLOBAL_AGGREGATE_FIELDS, 2), key=lambda pair: stable_key("coverage", *pair))
    for field_1, field_2 in pairs[:20]:
        count_1 = int(pd.to_numeric(comp[field_1], errors="coerce").notna().sum())
        count_2 = int(pd.to_numeric(comp[field_2], errors="coerce").notna().sum())
        answer = {
            "property_1": field_1, "count_1": count_1,
            "property_2": field_2, "count_2": count_2,
            "higher_coverage_property": field_1 if count_1 > count_2 else field_2 if count_2 > count_1 else "equal",
            "count_difference": abs(count_1 - count_2),
        }
        spec = {"operation": "coverage_comparison", "fields": [field_1, field_2]}
        cases.append(base.case(
            f"G{next_id:03d}", CATEGORY_GLOBAL, "coverage_comparison",
            f"Tüm hesaplamalı veri kümesinde '{field_1}' ile '{field_2}' alanlarının dolu kayıt kapsamını karşılaştır. İki sayıyı, daha yüksek kapsamlı alanı ve sayı farkını ver.",
            answer,
            source_tables=["computational_properties"], structured_plan="Count non-null values for two fields -> compare coverage.",
            graphrag_method="global", numeric_fields=["count_1", "count_2", "count_difference"], structured_query=spec,
        ))
        next_id += 1


def add_semantic_cases(cases: list[dict[str, Any]], sources: Mapping[str, Any]) -> None:
    next_id = case_number(cases, "S") + 1
    demo = sources["demo"]

    # A property justification identifies the MOF; the requested answer is a different property.
    candidates: list[tuple[str, Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]] = []
    for record in demo:
        props = [row for row in record.get("experimental_properties", []) if isinstance(row, Mapping) and len(base.clean(row.get("justification"))) >= 60]
        if len(props) < 2 or not first_doi(record):
            continue
        clue_prop = max(props, key=lambda row: len(base.clean(row.get("justification"))))
        targets = [row for row in props if row is not clue_prop]
        target = sorted(targets, key=lambda row: stable_key("semantic-target", record.get("refcode"), row.get("name")))[0]
        candidates.append((stable_key("property-clue", record.get("refcode")), record, clue_prop, target))
    for _, record, clue_prop, target in sorted(candidates)[:25]:
        refcode = canonical_refcode(record.get("refcode")); doi = base.clean(target.get("reference")) or first_doi(record)
        clue = sanitized_clue(clue_prop.get("justification"), record)
        cases.append(base.case(
            f"S{next_id:03d}", CATEGORY_SEMANTIC, "literature_clue_to_other_property",
            f"Şu yayın kanıtının ait olduğu MOF'u bul: {clue}. Aynı MOF için bağlantılı başka deneysel bulgu olan '{base.clean(target.get('name'))}' değerini, birimini, CSD kodunu ve DOI'yi ver.",
            {"csd_refcode": refcode, "property": base.clean(target.get("name")), "value": base.clean(target.get("value")), "unit": base.clean(target.get("units")), "doi": doi},
            source_tables=["demo.experimental_properties"], refcodes=[refcode], dois=[doi], evidence=[clue_prop.get("justification"), target.get("justification")],
            structured_plan="Semantic property clue -> MOF neighborhood -> different property.", graphrag_method="local",
            access_scope="text_only", structured_query={"operation": "no_structured_match"},
        ))
        next_id += 1

    # An application clue identifies the MOF; synthesis fields must be gathered elsewhere in its graph neighborhood.
    app_candidates: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    for record in demo:
        synthesis = record.get("synthesis") or {}
        if not all(base.clean(synthesis.get(key)) for key in ("metal_precursor", "linker", "solvent")):
            continue
        for app in record.get("applications", []):
            if isinstance(app, Mapping) and len(base.clean(app.get("justification"))) >= 60:
                app_candidates.append((stable_key("application-clue", record.get("refcode"), app.get("name")), record, app))
    if len(app_candidates) < 18:
        raise ValueError(f"Only {len(app_candidates)} application clues available")
    for _, record, app in sorted(app_candidates)[:18]:
        refcode = canonical_refcode(record.get("refcode")); synthesis = record.get("synthesis") or {}; doi = base.clean(synthesis.get("reference")) or first_doi(record)
        clue = sanitized_clue(app.get("justification"), record)
        cases.append(base.case(
            f"S{next_id:03d}", CATEGORY_SEMANTIC, "application_clue_to_synthesis",
            f"Aşağıdaki uygulama kanıtının işaret ettiği MOF'u belirle: {clue}. Bu MOF'un sentez metal öncülünü, bağlayıcısını, çözücüsünü, CSD kodunu ve DOI'yi ver.",
            {"csd_refcode": refcode, "metal_precursor": base.clean(synthesis.get("metal_precursor")), "linker": base.clean(synthesis.get("linker")), "solvent": base.clean(synthesis.get("solvent")), "doi": doi},
            source_tables=["demo.applications", "demo.synthesis"], refcodes=[refcode], dois=[doi], evidence=[app.get("justification"), synthesis.get("procedure")],
            structured_plan="Semantic application clue -> MOF neighborhood -> synthesis evidence.", graphrag_method="local",
            access_scope="text_only", structured_query={"operation": "no_structured_match"},
        ))
        next_id += 1

    # A synthesis procedure identifies the MOF; an experimental result must then be found.
    synthesis_candidates: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    for record in demo:
        synthesis = record.get("synthesis") or {}
        procedure = base.clean(synthesis.get("procedure"))
        props = [row for row in record.get("experimental_properties", []) if isinstance(row, Mapping) and base.clean(row.get("name"))]
        if len(procedure) < 60 or not props or not first_doi(record):
            continue
        target = sorted(props, key=lambda row: stable_key("synthesis-target", record.get("refcode"), row.get("name")))[0]
        synthesis_candidates.append((stable_key("synthesis-clue", record.get("refcode")), record, target))
    for _, record, target in sorted(synthesis_candidates)[:30]:
        refcode = canonical_refcode(record.get("refcode")); synthesis = record.get("synthesis") or {}
        doi = base.clean(target.get("reference")) or first_doi(record)
        clue = sanitized_clue(synthesis.get("procedure"), record)
        cases.append(base.case(
            f"S{next_id:03d}", CATEGORY_SEMANTIC, "synthesis_clue_to_property",
            f"Şu sentez tarifinin ait olduğu MOF'u bul: {clue}. Bağlantılı deneysel '{base.clean(target.get('name'))}' sonucunu, birimini, CSD kodunu ve DOI'yi ver.",
            {"csd_refcode": refcode, "property": base.clean(target.get("name")), "value": base.clean(target.get("value")), "unit": base.clean(target.get("units")), "doi": doi},
            source_tables=["demo.synthesis", "demo.experimental_properties"], refcodes=[refcode], dois=[doi], evidence=[synthesis.get("procedure"), target.get("justification")],
            structured_plan="Semantic synthesis clue -> MOF neighborhood -> experimental property.", graphrag_method="local",
            access_scope="text_only", structured_query={"operation": "no_structured_match"},
        ))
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
        {"name": name, "path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": base.sha256_file(path)}
        for name, path in sorted(sources["paths"].items())
    ]
    payload = {
        "version": VERSION,
        "status": "frozen_diversity_trend_test_set",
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
        "new_style_distribution": dict(Counter(row["subcategory"] for row in cases[600:])),
        "data_scope": {
            "canonical_mofs": int(sources["mofs"]["refcode"].nunique()),
            "computational_profiles": int(sources["computational"]["refcode"].nunique()),
            "descriptor_profiles": int(sources["descriptors"]["refcode"].nunique()),
            "water_observations": int(len(sources["water"])),
            "rich_demo_records": int(len(sources["demo"])),
        },
        "research_design": {
            **original["research_design"],
            "trend_sample_sizes": [30, 50, 100, 150, 250, 350, 500, 600, 750, 900, 1100],
            "trend_sampling": "cumulative frozen order plus repeated stratified subsampling",
            "original_600_cases_preserved": True,
            "evaluation_frozen_before_1100_case_run": True,
            "new_question_families": list(EXPECTED_NEW_STYLES),
        },
        "sources": source_manifest,
        "cases_sha256": base.canonical_json_sha256(cases),
        "cases": cases,
    }
    validate_payload(payload, original)
    return payload


def validate_payload(payload: dict[str, Any], original: dict[str, Any] | None = None) -> dict[str, Any]:
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) != 1100:
        raise ValueError(f"Expected exactly 1100 cases, got {len(cases) if isinstance(cases, list) else type(cases)}")
    distribution = Counter(row["category"] for row in cases)
    if distribution != Counter(EXPECTED_DISTRIBUTION):
        raise ValueError(f"Wrong category distribution: {distribution}")
    access = Counter(row["access_scope"] for row in cases)
    if access != Counter(EXPECTED_ACCESS_DISTRIBUTION):
        raise ValueError(f"Wrong access distribution: {access}")
    styles = Counter(row["subcategory"] for row in cases[600:])
    if styles != Counter(EXPECTED_NEW_STYLES):
        raise ValueError(f"Wrong new-style distribution: {styles}")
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
    if cases[:600] != original["cases"]:
        raise ValueError("The frozen 600-case prefix changed")
    expected_hash = base.canonical_json_sha256(cases)
    if payload.get("cases_sha256") != expected_hash:
        raise ValueError("cases_sha256 mismatch")
    return {
        "question_count": len(cases),
        "distribution": dict(distribution),
        "access_scope_distribution": dict(access),
        "new_style_distribution": dict(styles),
        "cases_sha256": expected_hash,
    }


def write_markdown(payload: Mapping[str, Any], path: Path, *, include_answers: bool) -> None:
    titles = {
        CATEGORY_FACTOID: "Doğrudan özellik / yerel karar",
        CATEGORY_MULTIHOP: "Çok aşamalı / ilişkisel",
        CATEGORY_GLOBAL: "Küresel / grup ve trend",
        CATEGORY_SEMANTIC: "Anlamsal / çapraz yayın kanıtı",
    }
    lines = [
        "# 1100 Soruluk MOF Çeşitlilik Benchmarkı", "",
        f"- Sürüm: `{payload['version']}`",
        f"- Soru sayısı: {payload['question_count']}",
        f"- Vaka hash'i: `{payload['cases_sha256']}`",
        "- İlk 600 soru değiştirilmeden korunmuştur.", "",
        "| Kategori | Soru |", "|---|---:|",
    ]
    for category, count in EXPECTED_DISTRIBUTION.items():
        lines.append(f"| {titles[category]} | {count} |")
    lines.append("")
    for category in EXPECTED_DISTRIBUTION:
        lines.extend([f"## {titles[category]}", ""])
        for row in [item for item in payload["cases"] if item["category"] == category]:
            lines.extend([f"### {row['id']} — {row['subcategory']}", "", row["question"], ""])
            if include_answers:
                lines.extend(["```json", json.dumps(row["expected"], ensure_ascii=False, indent=2), "```", ""])
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def generate() -> dict[str, Any]:
    payload = build_payload()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(payload, OUTPUT_MD, include_answers=True)
    write_markdown(payload, OUTPUT_QUESTIONS_MD, include_answers=False)
    return payload


def validate_file(path: Path = OUTPUT_JSON) -> dict[str, Any]:
    return validate_payload(json.loads(path.read_text(encoding="utf-8")))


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
        "new_style_distribution": payload.get("new_style_distribution"),
        "cases_sha256": payload.get("cases_sha256"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
