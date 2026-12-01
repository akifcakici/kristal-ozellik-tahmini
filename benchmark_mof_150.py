"""Generate and validate the frozen 150-question MOF benchmark.

The benchmark is built only from the public MOF-ChemUnity files shipped with
this project.  Gold answers are computed from normalized source tables rather
than from either retrieval system, so both systems receive the same questions
and are scored against the same evidence.

Distribution:
    * 38 single-hop/factoid questions
    * 45 multi-hop/relational questions
    * 45 global/aggregation/trend questions
    * 22 semantic/free-text questions

Run:
    python benchmark_mof_150.py generate
    python benchmark_mof_150.py validate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from expanded_pipeline import DESCRIPTOR_GRAPH_FIELDS, canonical_refcode


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "mof_chemunity"
NORMALIZED_DIR = ROOT / "mof_graphrag_expanded" / "output" / "normalized"
OUTPUT_JSON = ROOT / "data" / "mof_benchmark_150_v4.json"
OUTPUT_MD = ROOT / "SORU_LISTESI_150.md"
OUTPUT_QUESTIONS_MD = ROOT / "SORULAR_150_SADECE.md"
VERSION = "mof-benchmark-150-v4"

CATEGORY_FACTOID = "single_hop_factoid"
CATEGORY_MULTIHOP = "multi_hop_relational"
CATEGORY_GLOBAL = "global_aggregation_trend"
CATEGORY_SEMANTIC = "semantic_unstructured"

EXPECTED_DISTRIBUTION = {
    CATEGORY_FACTOID: 38,
    CATEGORY_MULTIHOP: 45,
    CATEGORY_GLOBAL: 45,
    CATEGORY_SEMANTIC: 22,
}

COMPUTATIONAL_NUMERIC_FIELDS = [
    "Band gap (eV)",
    "density [g/cm^3]",
    "CO2 uptake at LP (mol/kg)",
    "CO2 uptake at HP (mol/kg)",
    "CH4 uptake at HP (mol/kg)",
    "Largest included sphere diameter (A)",
    "Total volumetric surface area (m^2/m^3)",
    "total_SA_gravimetric",
    "pure_CO2_kH",
    "pure_methane_kH",
]

FACTOID_COMPUTATIONAL_FIELDS = [
    "Band gap (eV)",
    "density [g/cm^3]",
    "CO2 uptake at LP (mol/kg)",
    "CO2 uptake at HP (mol/kg)",
    "CH4 uptake at HP (mol/kg)",
    "Largest included sphere diameter (A)",
    "total_SA_gravimetric",
    "Metal types",
    "Crystal system",
    "Space group",
]

FACTOID_DESCRIPTOR_FIELDS = [
    "Unitcell_volume",
    "Density",
    "POAV_cm^3/g",
    "PONAV_cm^3/g",
    "ASA_m^2/g",
    "NASA_m^2/g",
    "Largest_free_sphere",
    "Largest_included_sphere_along_free_path",
]

PREFERRED_IDENTITY_ALIASES = [
    "MROF-1",
    "DUT-49(Cu)",
    "PCN-200-ac",
    "ULMOF-1",
    "SNU-50",
    "UMCM-151",
    "NiMOF-74",
    "MIL-68",
    "JUC-199",
    "LIFM-40",
]

PREFERRED_MULTIHOP_ALIASES = [
    "UTSA-30",
    "URMOF-4",
    "HZIF-1W",
    "BioMIL-2",
    "YCM-101",
    "NTU-5",
    "BIF-80",
    "STA-16(Co)",
    "SCUTC-19",
    "UMCM-152",
]

SYNTHESIS_ALIASES = {
    "CUVVOG": "UTSA-67",
    "BOSHIC": "ZJU-7",
    "DUPJAB": "FJU-12",
    "RAYMIP": "JUC-101",
    "EQETAX": "NJU-Bai16",
    "CIXDUJ": "[In(OH)L]",
    "GIKMOD03": "Cu-SIP-3",
    "PIQMUZ": "FIR-12",
}

COMBINED_DEMO_SPECS = [
    ("BOSHIC", "ZJU-7", "Methane Uptake", "Methane Storage"),
    ("RAYMIP", "JUC-101", "CO2 Uptake", "Carbon Capture"),
    ("ATAYAX", "ATAYAX", "Thermal Stability", "Carbon Capture"),
    ("CIXDUJ", "[In(OH)L]", "Thermal Stability", "Catalysis"),
    ("AWIBOZ", "AWIBOZ", "Pore Volume", "Sensors"),
    ("PIQMUZ", "FIR-12", "Pore Volume", "Hydrogen Storage"),
    ("BAVWED", "BAVWED", "Water Stability", "Photoluminescence"),
]


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return re.sub(r"\s+", " ", str(value)).strip()


def json_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def normalize_text(value: Any) -> str:
    return clean(value).casefold()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def stable_order_key(*values: Any) -> str:
    return hashlib.sha256(
        "|".join(normalize_text(value) for value in values).encode("utf-8")
    ).hexdigest()


def load_sources() -> dict[str, Any]:
    required = {
        "aliases": NORMALIZED_DIR / "aliases.parquet",
        "computational": NORMALIZED_DIR / "computational_properties.parquet",
        "descriptors": NORMALIZED_DIR / "descriptors.parquet",
        "mofs": NORMALIZED_DIR / "mofs.parquet",
        "publications": NORMALIZED_DIR / "publications.parquet",
        "water": NORMALIZED_DIR / "water_facts.parquet",
        "demo": DATA_DIR / "demo.json",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing benchmark sources: " + ", ".join(missing))
    payload: dict[str, Any] = {
        key: (
            json.loads(path.read_text(encoding="utf-8"))
            if path.suffix == ".json"
            else pd.read_parquet(path)
        )
        for key, path in required.items()
    }
    payload["paths"] = required
    return payload


def unique_alias_index(aliases: pd.DataFrame) -> dict[str, dict[str, str]]:
    grouped = aliases.groupby(aliases["alias"].map(normalize_text), dropna=False)
    index: dict[str, dict[str, str]] = {}
    for key, rows in grouped:
        refcodes = sorted({canonical_refcode(value) for value in rows["refcode"]})
        if len(refcodes) != 1 or not key:
            continue
        row = rows.sort_values(["refcode", "doi", "alias"]).iloc[0]
        index[str(key)] = {
            "alias": clean(row["alias"]),
            "refcode": refcodes[0],
            "doi": clean(row["doi"]),
        }
    return index


def is_distinct_alias(alias: str) -> bool:
    lowered = normalize_text(alias)
    generic = {
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "compound 1",
        "compound 2",
        "compound 3",
        "compound 4",
        "complex 1",
        "complex 2",
        "complex 3",
        "polymer 1",
        "polymer 2",
    }
    return (
        4 <= len(alias) <= 60
        and lowered not in generic
        and not lowered.startswith("ccdc ")
        and any(char.isalpha() for char in alias)
        and any(char.isdigit() or char in "-[]()" for char in alias)
    )


def case(
    case_id: str,
    category: str,
    subcategory: str,
    question: str,
    answer: dict[str, Any],
    *,
    source_tables: list[str],
    refcodes: Iterable[str] = (),
    dois: Iterable[str] = (),
    evidence: Iterable[str] = (),
    structured_plan: str,
    graphrag_method: str,
    unordered_fields: Iterable[str] = (),
    numeric_fields: Iterable[str] = (),
    access_scope: str = "structured",
    structured_query: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": case_id,
        "split": "test",
        "category": category,
        "subcategory": subcategory,
        "question": clean(question),
        "expected": {key: json_value(value) for key, value in answer.items()},
        "evidence": {
            "source_tables": source_tables,
            "refcodes": sorted({canonical_refcode(value) for value in refcodes if clean(value)}),
            "dois": sorted({clean(value) for value in dois if clean(value)}),
            "text": [clean(value) for value in evidence if clean(value)],
        },
        "query_plan": {
            "structured_kg_control": structured_plan,
            "structured_query": dict(structured_query or {}),
            "graphrag": graphrag_method,
        },
        "access_scope": access_scope,
        "scoring": {
            "required_fields": list(answer),
            "unordered_fields": sorted(set(unordered_fields)),
            "numeric_fields": sorted(set(numeric_fields)),
            "numeric_relative_tolerance": 1e-6,
            "unicode_and_unit_normalization": True,
            "format_only_errors_are_separate": True,
        },
    }


def lookup_alias(index: dict[str, dict[str, str]], alias: str) -> dict[str, str]:
    row = index.get(normalize_text(alias))
    if row is None:
        raise ValueError(f"Required unique alias is unavailable: {alias}")
    return row


def demo_record_index(demo: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {canonical_refcode(row.get("refcode")): row for row in demo}


def demo_property(record: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [
        row
        for row in record.get("experimental_properties", [])
        if isinstance(row, dict) and clean(row.get("name")) == name
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name!r} property for {record.get('refcode')}")
    return matches[0]


def demo_application(record: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [
        row
        for row in record.get("applications", [])
        if isinstance(row, dict) and clean(row.get("name")) == name
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name!r} application for {record.get('refcode')}")
    return matches[0]


def add_factoid_cases(
    cases: list[dict[str, Any]], sources: dict[str, Any], alias_index: dict[str, dict[str, str]]
) -> None:
    computational: pd.DataFrame = sources["computational"]
    descriptors: pd.DataFrame = sources["descriptors"]
    water: pd.DataFrame = sources["water"]
    demo_index = demo_record_index(sources["demo"])

    for number, alias in enumerate(PREFERRED_IDENTITY_ALIASES, start=1):
        row = lookup_alias(alias_index, alias)
        cases.append(
            case(
                f"F{number:03d}",
                CATEGORY_FACTOID,
                "alias_to_csd",
                f"'{row['alias']}' adlı MOF'un kanonik CSD refcode'u nedir? Kaynak DOI'yi de ver.",
                {"alias": row["alias"], "csd_refcode": row["refcode"], "doi": row["doi"]},
                source_tables=["aliases"],
                refcodes=[row["refcode"]],
                dois=[row["doi"]],
                structured_plan="Exact alias match -> ALIAS_OF -> canonical CSD; return DOI.",
                graphrag_method="local",
                structured_query={"operation": "alias_lookup", "alias": row["alias"]},
            )
        )

    offset = 10
    used_refcodes: set[str] = set()
    for field_index, field in enumerate(FACTOID_COMPUTATIONAL_FIELDS, start=1):
        eligible = computational[
            computational[field].notna()
            & computational["DOI"].map(clean).ne("")
            & ~computational["refcode"].isin(used_refcodes)
        ].copy()
        eligible["_order"] = eligible.apply(
            lambda row: stable_order_key(VERSION, "factoid", field, row["refcode"]), axis=1
        )
        row = eligible.sort_values("_order").iloc[0]
        refcode = canonical_refcode(row["refcode"])
        used_refcodes.add(refcode)
        cases.append(
            case(
                f"F{offset + field_index:03d}",
                CATEGORY_FACTOID,
                "computational_property",
                f"CSD {refcode} için hesaplamalı '{field}' değeri nedir? Kaynak DOI'yi de ver.",
                {
                    "csd_refcode": refcode,
                    "property": field,
                    "value": json_value(row[field]),
                    "doi": clean(row["DOI"]),
                },
                source_tables=["computational_properties"],
                refcodes=[refcode],
                dois=[row["DOI"]],
                structured_plan=f"MOF({refcode}) -> HAS_COMPUTATIONAL_PROFILE -> field {field}.",
                graphrag_method="local",
                numeric_fields=["value"] if pd.api.types.is_number(row[field]) else [],
                structured_query={"operation": "computational_lookup", "refcode": refcode, "fields": [field]},
            )
        )

    offset = 20
    used_refcodes.clear()
    for field_index, field in enumerate(FACTOID_DESCRIPTOR_FIELDS, start=1):
        if field not in descriptors:
            raise ValueError(f"Descriptor field missing: {field}")
        eligible = descriptors[
            descriptors[field].notna() & ~descriptors["refcode"].isin(used_refcodes)
        ].copy()
        eligible["_order"] = eligible.apply(
            lambda row: stable_order_key(VERSION, "descriptor", field, row["refcode"]), axis=1
        )
        row = eligible.sort_values("_order").iloc[0]
        refcode = canonical_refcode(row["refcode"])
        used_refcodes.add(refcode)
        cases.append(
            case(
                f"F{offset + field_index:03d}",
                CATEGORY_FACTOID,
                "geometric_descriptor",
                f"CSD {refcode} için geometrik tanımlayıcı '{field}' değeri nedir?",
                {"csd_refcode": refcode, "descriptor": field, "value": json_value(row[field])},
                source_tables=["descriptors"],
                refcodes=[refcode],
                structured_plan=f"MOF({refcode}) -> HAS_DESCRIPTOR_PROFILE -> field {field}.",
                graphrag_method="local",
                numeric_fields=["value"],
                structured_query={"operation": "descriptor_lookup", "refcode": refcode, "fields": [field]},
            )
        )

    # Five direct water observations, including only unambiguous rows here.
    water_grouped = (
        water.groupby("refcode")
        .filter(lambda rows: rows["label"].nunique() == 1)
        .sort_values(["refcode", "doi"])
        .drop_duplicates("refcode")
        .copy()
    )
    water_grouped["_order"] = water_grouped.apply(
        lambda row: stable_order_key(VERSION, "water-factoid", row["refcode"]), axis=1
    )
    for index, (_, row) in enumerate(water_grouped.sort_values("_order").head(5).iterrows(), start=29):
        refcode = canonical_refcode(row["refcode"])
        cases.append(
            case(
                f"F{index:03d}",
                CATEGORY_FACTOID,
                "water_stability",
                f"CSD {refcode} için yayımlanmış su kararlılığı etiketi nedir? Kaynak DOI'yi ver.",
                {"csd_refcode": refcode, "water_stability": clean(row["label"]), "doi": clean(row["doi"])},
                source_tables=["water_facts"],
                refcodes=[refcode],
                dois=[row["doi"]],
                evidence=[row.get("evidence")],
                structured_plan=f"MOF({refcode}) -> HAS_WATER_STABILITY_OBSERVATION -> source DOI.",
                graphrag_method="local",
                structured_query={"operation": "water_lookup", "refcode": refcode},
            )
        )

    demo_specs = [
        ("CUVVOG", "BET Surface Area"),
        ("BOSHIC", "Methane Uptake"),
        ("RAYMIP", "CO2 Uptake"),
        ("DUPJAB", "Pore Volume"),
        ("EQETAX", "Methane Uptake"),
    ]
    for index, (refcode, property_name) in enumerate(demo_specs, start=34):
        record = demo_index[refcode]
        prop = demo_property(record, property_name)
        doi = clean(prop.get("reference")) or clean(record.get("references", [""])[0])
        cases.append(
            case(
                f"F{index:03d}",
                CATEGORY_FACTOID,
                "experimental_property",
                f"CSD {refcode} için deneysel '{property_name}' değeri, birimi ve ölçüm koşulu nedir? Kaynak DOI'yi de ver.",
                {
                    "csd_refcode": refcode,
                    "property": property_name,
                    "value": clean(prop.get("value")),
                    "unit": clean(prop.get("units")),
                    "condition": clean(prop.get("condition")),
                    "doi": doi,
                },
                source_tables=["demo.experimental_properties"],
                refcodes=[refcode],
                dois=[doi],
                evidence=[prop.get("justification")],
                structured_plan=f"MOF({refcode}) -> HAS_EXPERIMENTAL_PROPERTY({property_name}).",
                graphrag_method="local",
                structured_query={"operation": "demo_experimental_lookup", "refcode": refcode, "property": property_name},
            )
        )


def add_multihop_cases(
    cases: list[dict[str, Any]], sources: dict[str, Any], alias_index: dict[str, dict[str, str]]
) -> None:
    computational: pd.DataFrame = sources["computational"].set_index("refcode", drop=False)
    water: pd.DataFrame = sources["water"]
    demo_index = demo_record_index(sources["demo"])

    property_pairs = [
        ("Band gap (eV)", "density [g/cm^3]"),
        ("CO2 uptake at LP (mol/kg)", "CO2 uptake at HP (mol/kg)"),
        ("CH4 uptake at HP (mol/kg)", "Largest included sphere diameter (A)"),
        ("total_SA_gravimetric", "density [g/cm^3]"),
        ("pure_CO2_kH", "pure_methane_kH"),
    ]
    used_alias_profile_refcodes: set[str] = set()
    for index in range(1, 11):
        fields = property_pairs[(index - 1) % len(property_pairs)]
        candidates: list[tuple[str, dict[str, str], pd.Series]] = []
        for linked in alias_index.values():
            alias = linked["alias"]
            refcode = linked["refcode"]
            if (
                refcode in used_alias_profile_refcodes
                or not is_distinct_alias(alias)
                or refcode not in computational.index
            ):
                continue
            row = computational.loc[refcode]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            if any(pd.isna(row[field]) for field in fields) or not clean(row["DOI"]):
                continue
            candidates.append(
                (
                    stable_order_key(
                        VERSION, "multihop-alias", index, alias, refcode
                    ),
                    linked,
                    row,
                )
            )
        if not candidates:
            raise ValueError(f"No unique alias candidate has fields {fields}")
        _, linked, row = min(candidates, key=lambda item: item[0])
        alias = linked["alias"]
        refcode = linked["refcode"]
        used_alias_profile_refcodes.add(refcode)
        answer = {
            "alias": linked["alias"],
            "csd_refcode": refcode,
            "property_1": fields[0],
            "value_1": json_value(row[fields[0]]),
            "property_2": fields[1],
            "value_2": json_value(row[fields[1]]),
            "doi": clean(row["DOI"]) or linked["doi"],
        }
        cases.append(
            case(
                f"M{index:03d}",
                CATEGORY_MULTIHOP,
                "alias_profile_publication",
                f"'{alias}' adını önce kanonik CSD kaydına eşleştir; ardından '{fields[0]}' ve '{fields[1]}' değerlerini ve kaynak DOI'yi ver.",
                answer,
                source_tables=["aliases", "computational_properties"],
                refcodes=[refcode],
                dois=[answer["doi"]],
                structured_plan="Alias -> ALIAS_OF -> MOF -> HAS_COMPUTATIONAL_PROFILE and REPORTED_IN.",
                graphrag_method="local",
                numeric_fields=["value_1", "value_2"],
                structured_query={"operation": "alias_computational_lookup", "alias": alias, "fields": list(fields)},
            )
        )

    # Ten alias -> MOF -> water observation -> publication paths.
    alias_rows = sources["aliases"].copy()
    alias_rows["_norm"] = alias_rows["alias"].map(normalize_text)
    alias_rows = alias_rows[alias_rows["_norm"].isin(alias_index)]
    water_join = water.merge(alias_rows[["refcode", "alias"]], on="refcode", how="inner")
    water_join = water_join[water_join["alias"].map(is_distinct_alias)].copy()
    conflict_counts = water.groupby("refcode")["label"].nunique()
    water_join = water_join[
        water_join["refcode"].map(conflict_counts).eq(1)
    ].drop_duplicates(["refcode", "alias"])
    water_join["_order"] = water_join.apply(
        lambda row: stable_order_key(VERSION, "multihop-water", row["alias"], row["refcode"]), axis=1
    )
    selected_water = water_join.sort_values("_order").drop_duplicates("refcode").head(10)
    if len(selected_water) != 10:
        raise ValueError("Could not select ten unique alias-water paths")
    for local_index, (_, row) in enumerate(selected_water.iterrows(), start=11):
        refcode = canonical_refcode(row["refcode"])
        cases.append(
            case(
                f"M{local_index:03d}",
                CATEGORY_MULTIHOP,
                "alias_water_publication",
                f"'{clean(row['alias'])}' adının CSD eşleşmesini, su kararlılığı etiketini ve bu gözlemin DOI'sini birlikte ver.",
                {
                    "alias": clean(row["alias"]),
                    "csd_refcode": refcode,
                    "water_stability": clean(row["label"]),
                    "doi": clean(row["doi"]),
                },
                source_tables=["aliases", "water_facts"],
                refcodes=[refcode],
                dois=[row["doi"]],
                evidence=[row.get("evidence")],
                structured_plan="Alias -> ALIAS_OF -> MOF -> HAS_WATER_STABILITY_OBSERVATION -> DOI.",
                graphrag_method="local",
                structured_query={"operation": "alias_water_lookup", "alias": clean(row["alias"])},
            )
        )

    # Ten constrained filtered maxima: relation/filter/ranking paths.
    comp = sources["computational"]
    metal_specs = [
        ("Zn", "CO2 uptake at HP (mol/kg)"),
        ("Cu", "CH4 uptake at HP (mol/kg)"),
        ("Cd", "Band gap (eV)"),
        ("Co", "Largest included sphere diameter (A)"),
        ("Ag", "density [g/cm^3]"),
        ("Mn", "CO2 uptake at LP (mol/kg)"),
        ("Ni", "total_SA_gravimetric"),
        ("Fe", "pure_CO2_kH"),
        ("Tb", "Band gap (eV)"),
        ("Gd", "Largest included sphere diameter (A)"),
    ]
    for local_index, (metal, field) in enumerate(metal_specs, start=21):
        eligible = comp[(comp["Metal types"] == metal) & comp[field].notna()].copy()
        max_value = eligible[field].max()
        winners = eligible[eligible[field] == max_value].sort_values("refcode")
        winner = winners.iloc[0]
        refcodes = [canonical_refcode(value) for value in winners["refcode"]]
        dois = [clean(value) for value in winners["DOI"] if clean(value)]
        cases.append(
            case(
                f"M{local_index:03d}",
                CATEGORY_MULTIHOP,
                "filtered_extreme",
                f"'Metal types' alanı tam olarak {metal} olan MOF'lar içinde '{field}' değeri en yüksek olan CSD kaydı hangisidir? Değeri ve DOI'yi ver.",
                {
                    "metal": metal,
                    "property": field,
                    "maximum": json_value(max_value),
                    "csd_refcodes": refcodes,
                    "dois": dois,
                },
                source_tables=["computational_properties"],
                refcodes=refcodes,
                dois=dois,
                structured_plan=f"Filter Metal types={metal} -> rank {field} DESC -> join publication.",
                graphrag_method="global",
                unordered_fields=["csd_refcodes", "dois"],
                numeric_fields=["maximum"],
                structured_query={"operation": "filtered_maximum", "filter_field": "Metal types", "filter_value": metal, "field": field},
            )
        )

    for local_index, (refcode, alias) in enumerate(SYNTHESIS_ALIASES.items(), start=31):
        record = demo_index[refcode]
        synthesis = record.get("synthesis") or {}
        doi = clean(synthesis.get("reference")) or clean(record.get("references", [""])[0])
        cases.append(
            case(
                f"M{local_index:03d}",
                CATEGORY_MULTIHOP,
                "alias_synthesis_publication",
                f"'{alias}' için CSD refcode, metal öncülü, bağlayıcı, çözücü, sıcaklık, reaksiyon süresi ve kaynak DOI nedir?",
                {
                    "alias": alias,
                    "csd_refcode": refcode,
                    "metal_precursor": clean(synthesis.get("metal_precursor")),
                    "linker": clean(synthesis.get("linker")),
                    "solvent": clean(synthesis.get("solvent")),
                    "temperature": clean(synthesis.get("temperature")),
                    "reaction_time": clean(synthesis.get("reaction_time")),
                    "doi": doi,
                },
                source_tables=["aliases", "demo.synthesis"],
                refcodes=[refcode],
                dois=[doi],
                evidence=[synthesis.get("procedure")],
                structured_plan="Alias -> ALIAS_OF -> MOF -> HAS_SYNTHESIS -> REPORTED_IN.",
                graphrag_method="local",
                access_scope="hybrid",
                structured_query={"operation": "demo_synthesis_lookup", "refcode": refcode, "identifier": alias},
            )
        )

    for local_index, (refcode, identifier, prop_name, app_name) in enumerate(COMBINED_DEMO_SPECS, start=39):
        record = demo_index[refcode]
        prop = demo_property(record, prop_name)
        app = demo_application(record, app_name)
        doi = clean(app.get("reference")) or clean(prop.get("reference")) or clean(record.get("references", [""])[0])
        cases.append(
            case(
                f"M{local_index:03d}",
                CATEGORY_MULTIHOP,
                "experimental_property_application",
                f"'{identifier}' için '{prop_name}' bulgusunu ve '{app_name}' uygulamasının tam durumunu birlikte ver; CSD kodunu ve DOI'yi ekle.",
                {
                    "identifier": identifier,
                    "csd_refcode": refcode,
                    "property": prop_name,
                    "value": clean(prop.get("value")),
                    "unit": clean(prop.get("units")),
                    "condition": clean(prop.get("condition")),
                    "application": app_name,
                    "status": clean(app.get("recommendation")),
                    "doi": doi,
                },
                source_tables=["demo.experimental_properties", "demo.applications"],
                refcodes=[refcode],
                dois=[doi],
                evidence=[prop.get("justification"), app.get("justification")],
                structured_plan="Alias -> MOF -> experimental observation AND application observation -> DOI.",
                graphrag_method="local",
                access_scope="hybrid",
                structured_query={"operation": "demo_property_application_lookup", "refcode": refcode, "identifier": identifier, "property": prop_name, "application": app_name},
            )
        )


def add_global_cases(cases: list[dict[str, Any]], sources: dict[str, Any]) -> None:
    comp: pd.DataFrame = sources["computational"]
    aliases: pd.DataFrame = sources["aliases"]
    descriptors: pd.DataFrame = sources["descriptors"]
    water: pd.DataFrame = sources["water"]
    mofs: pd.DataFrame = sources["mofs"]
    publications: pd.DataFrame = sources["publications"]

    number = 1
    for field in COMPUTATIONAL_NUMERIC_FIELDS:
        series = pd.to_numeric(comp[field], errors="coerce").dropna()
        for operation in ("maximum", "minimum", "mean"):
            if operation == "maximum":
                value = series.max()
                rows = comp[pd.to_numeric(comp[field], errors="coerce") == value]
                refcodes = sorted(canonical_refcode(value) for value in rows["refcode"])
                answer = {"property": field, "operation": operation, "value": json_value(value), "csd_refcodes": refcodes, "n": int(series.count())}
                question = f"Tüm veri kümesinde '{field}' için en yüksek değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver."
                unordered = ["csd_refcodes"]
            elif operation == "minimum":
                value = series.min()
                rows = comp[pd.to_numeric(comp[field], errors="coerce") == value]
                refcodes = sorted(canonical_refcode(value) for value in rows["refcode"])
                answer = {"property": field, "operation": operation, "value": json_value(value), "csd_refcodes": refcodes, "n": int(series.count())}
                question = f"Tüm veri kümesinde '{field}' için en düşük değer nedir ve hangi CSD kaydına/kayıtlarına aittir? Geçerli kayıt sayısını da ver."
                unordered = ["csd_refcodes"]
            else:
                value = series.mean()
                refcodes = []
                answer = {"property": field, "operation": operation, "value": json_value(value), "n": int(series.count())}
                question = f"Tüm veri kümesinde '{field}' alanının ortalaması nedir? Hesaba giren kayıt sayısını da ver."
                unordered = []
            cases.append(
                case(
                    f"G{number:03d}",
                    CATEGORY_GLOBAL,
                    "numeric_aggregate",
                    question,
                    answer,
                    source_tables=["computational_properties"],
                    refcodes=refcodes,
                    structured_plan=f"Aggregate {operation.upper()} over numeric field {field}; return count and ties.",
                    graphrag_method="global",
                    unordered_fields=unordered,
                    numeric_fields=["value"],
                    structured_query={"operation": "numeric_aggregate", "field": field, "aggregate": operation},
                )
            )
            number += 1

    corpus_questions = [
        (
            "canonical_mof_count",
            "Birleştirilmiş açık veri kümesinde kaç kanonik CSD/MOF kaydı vardır?",
            {"canonical_mofs": int(mofs["refcode"].nunique())},
            ["mofs"],
        ),
        (
            "computational_profile_count",
            "Kaç MOF için hesaplamalı özellik profili bulunmaktadır?",
            {"computational_profiles": int(comp["refcode"].nunique())},
            ["computational_properties"],
        ),
        (
            "descriptor_profile_count",
            "Kaç MOF için geometrik/RAC tanımlayıcı profili bulunmaktadır?",
            {"descriptor_profiles": int(descriptors["refcode"].nunique())},
            ["descriptors"],
        ),
        (
            "alias_relation_count",
            "Veri kümesinde kaç benzersiz alias-CSD eşleştirme ilişkisi vardır?",
            {"alias_csd_relations": int(aliases[["alias", "refcode"]].drop_duplicates().shape[0])},
            ["aliases"],
        ),
        (
            "water_distribution",
            "Su kararlılığı gözlemlerinin Stable/Unstable dağılımı ve toplamı nedir?",
            {
                "Stable": int((water["label"] == "Stable").sum()),
                "Unstable": int((water["label"] == "Unstable").sum()),
                "total": int(len(water)),
            },
            ["water_facts"],
        ),
        (
            "publication_count",
            "Birleştirilmiş veri kümesinde DOI ile temsil edilen kaç benzersiz yayın vardır?",
            {"publications": int(publications["doi"].map(clean).replace("", pd.NA).nunique())},
            ["publications"],
        ),
        (
            "rich_demo_count",
            "Deneysel özellik, uygulama ve sentez metni içeren zengin açık demo kaç MOF kaydı barındırır?",
            {"rich_demo_records": int(len(sources["demo"]))},
            ["demo"],
        ),
    ]
    for subcategory, question, answer, tables in corpus_questions:
        cases.append(
            case(
                f"G{number:03d}",
                CATEGORY_GLOBAL,
                subcategory,
                question,
                answer,
                source_tables=tables,
                structured_plan="COUNT/GROUP BY over the complete frozen source table.",
                graphrag_method="global",
                numeric_fields=list(answer),
                structured_query={"operation": subcategory},
            )
        )
        number += 1

    metal_counts = comp["Metal types"].map(clean).replace("", pd.NA).value_counts()
    crystal_counts = comp["Crystal system"].map(clean).replace("", pd.NA).value_counts()
    journal_counts = comp["Journal"].map(clean).replace("", pd.NA).value_counts()

    grouped_specs: list[tuple[str, str, dict[str, Any], list[str], list[str]]] = []
    grouped_specs.append(
        (
            "top_metal_types",
            "'Metal types' alanında en sık görülen ilk üç değer ve kayıt sayıları nelerdir?",
            {"top_3": [{"metal": clean(key), "count": int(value)} for key, value in metal_counts.head(3).items()]},
            ["computational_properties"],
            ["top_3"],
        )
    )
    grouped_specs.append(
        (
            "top_crystal_systems",
            "Veri kümesindeki en yaygın üç kristal sistemi ve kayıt sayıları nelerdir?",
            {"top_3": [{"crystal_system": clean(key), "count": int(value)} for key, value in crystal_counts.head(3).items()]},
            ["computational_properties"],
            ["top_3"],
        )
    )
    grouped_specs.append(
        (
            "top_journals",
            "Hesaplamalı tabloda en çok MOF kaydıyla ilişkilendirilen ilk üç dergi ve sayıları nelerdir?",
            {"top_3": [{"journal": clean(key), "count": int(value)} for key, value in journal_counts.head(3).items()]},
            ["computational_properties"],
            ["top_3"],
        )
    )

    density_group = comp.dropna(subset=["density [g/cm^3]"]).groupby("Crystal system")["density [g/cm^3]"].agg(["mean", "count"])
    density_group = density_group[density_group["count"] >= 50]
    density_winner = density_group.sort_values(["mean", "count"], ascending=[False, False]).iloc[0]
    density_name = clean(density_group.sort_values(["mean", "count"], ascending=[False, False]).index[0])
    grouped_specs.append(
        (
            "crystal_system_highest_mean_density",
            "En az 50 yoğunluk kaydı olan kristal sistemleri arasında ortalama 'density [g/cm^3]' değeri en yüksek olan hangisidir? Ortalama ve n değerini ver.",
            {"crystal_system": density_name, "mean_density": json_value(density_winner["mean"]), "n": int(density_winner["count"])},
            ["computational_properties"],
            [],
        )
    )

    common_metals = set(metal_counts.head(10).index)
    band_group = comp[comp["Metal types"].isin(common_metals)].dropna(subset=["Band gap (eV)"]).groupby("Metal types")["Band gap (eV)"].agg(["mean", "count"])
    band_winner = band_group.sort_values(["mean", "count"], ascending=[False, False]).iloc[0]
    band_name = clean(band_group.sort_values(["mean", "count"], ascending=[False, False]).index[0])
    grouped_specs.append(
        (
            "common_metal_highest_mean_bandgap",
            "En sık görülen 10 'Metal types' değeri içinde ortalama bant aralığı en yüksek grup hangisidir? Ortalama 'Band gap (eV)' ve n değerini ver.",
            {"metal": band_name, "mean_band_gap_eV": json_value(band_winner["mean"]), "n": int(band_winner["count"])},
            ["computational_properties"],
            [],
        )
    )

    grouped_specs.append(
        (
            "bandgap_coverage",
            "Hesaplamalı MOF kayıtlarının yüzde kaçında 'Band gap (eV)' değeri bulunmaktadır? Pay, payda ve yüzdeyi ver.",
            {
                "with_band_gap": int(comp["Band gap (eV)"].notna().sum()),
                "total": int(len(comp)),
                "percentage": json_value(100 * comp["Band gap (eV)"].notna().mean()),
            },
            ["computational_properties"],
            [],
        )
    )
    grouped_specs.append(
        (
            "stable_water_percentage",
            "Su kararlılığı gözlemlerinin yüzde kaçı Stable etiketlidir? Pay, payda ve yüzdeyi ver.",
            {
                "stable": int((water["label"] == "Stable").sum()),
                "total": int(len(water)),
                "percentage": json_value(100 * (water["label"] == "Stable").mean()),
            },
            ["water_facts"],
            [],
        )
    )

    corr_fields = ["Largest included sphere diameter (A)", "CO2 uptake at LP (mol/kg)"]
    corr_rows = comp[corr_fields].dropna()
    corr_value = corr_rows.corr(method="pearson").iloc[0, 1]
    direction = "positive" if corr_value > 0 else "negative" if corr_value < 0 else "none"
    grouped_specs.append(
        (
            "sphere_co2_correlation",
            "'Largest included sphere diameter (A)' ile 'CO2 uptake at LP (mol/kg)' arasındaki Pearson korelasyonunun yönü ve katsayısı nedir? n değerini ver.",
            {"direction": direction, "pearson_r": json_value(corr_value), "n": int(len(corr_rows))},
            ["computational_properties"],
            [],
        )
    )

    for subcategory, question, answer, tables, unordered in grouped_specs:
        numeric = [key for key in answer if key not in {"top_3", "direction", "metal", "crystal_system"}]
        cases.append(
            case(
                f"G{number:03d}",
                CATEGORY_GLOBAL,
                subcategory,
                question,
                answer,
                source_tables=tables,
                structured_plan="GROUP BY / aggregate over all rows in the frozen table.",
                graphrag_method="global",
                unordered_fields=unordered,
                numeric_fields=numeric,
                structured_query={"operation": subcategory},
            )
        )
        number += 1


def add_semantic_cases(cases: list[dict[str, Any]], sources: dict[str, Any]) -> None:
    demo = demo_record_index(sources["demo"])

    # Questions are intentionally paraphrased instead of copying the stored
    # relation labels. Gold fields are still pulled directly from source rows.
    specs: list[dict[str, Any]] = [
        {"refcode": "BOSHIC", "kind": "application_property", "property": "Methane Uptake", "application": "Methane Storage", "question": "Açık metal merkezleri, uygun gözenekleri ve kalıcı porozitesi sayesinde 35 bar ve 298 K'de yüksek CH4 depoladığı anlatılan yapı hangisidir? CSD kodunu, metan alımını ve uygulama durumunu ver."},
        {"refcode": "RAYMIP", "kind": "application_property", "property": "CO2 Uptake", "application": "Hydrogen Storage", "question": "BET alanı çok yüksek olan ve 30 atm/77 K'de H2 adsorpsiyonu nedeniyle gaz depolama için önerilen yapı hangisidir? CSD kodunu, CO2 alımını ve hidrojen depolama durumunu ver."},
        {"refcode": "CIXDUJ", "kind": "application_property", "property": "Water Stability", "application": "Catalysis", "question": "Suda ve organik çözücülerde kararlı kalıp süzme ile geri kazanılabilen ve tekrar kullanılabilen Lewis asit katalizörü hangi MOF'tur? Su kararlılığı ve kataliz durumunu ver."},
        {"refcode": "AWIBOZ", "kind": "all_applications", "question": "Nitrobenzaldehit ile lüminesans söndürme ve Henry reaksiyonlarında heterojen asimetrik kataliz davranışı anlatılan CSD kaydı hangisidir? Kayıtlı tüm uygulama-durum çiftlerini ver."},
        {"refcode": "ATAYAX", "kind": "application_property", "property": "Thermal Stability", "application": "Carbon Capture", "question": "Çözücü uzaklaştırıldığında ısıtmayla çerçevesi kararsızlaşan ve açık gözenekli gaz depolama yapısı elde edilemeyen MOF hangisidir? Termal bulguyu ve karbon yakalama durumunu ver."},
        {"refcode": "AHOBEG", "kind": "water_evidence", "property": "Water Stability", "question": "Suda ve yaygın organik çözücülerde çözünmediği bildirilen (3,4,4)-bağlantılı 3B ağın CSD kodu ve su kararlılığı etiketi nedir?"},
        {"refcode": "WAJHOG", "kind": "water_evidence", "property": "Water Stability", "question": "Nemli atmosfere çıkar çıkmaz tek kristalliğini kaybeden ve hidratlanınca yapısal yeniden düzenlenme gösteren MOF'un CSD kodu ve su kararlılığı etiketi nedir?"},
        {"refcode": "NUKNEN", "kind": "two_properties", "properties": ["Water Stability", "Thermal Stability"], "question": "Havada kararlı, suda ve yaygın organik çözücülerde çözünmeyen; TGA'da 320 °C'ye kadar dayanan yapı hangisidir? CSD kodunu ve iki kararlılık bulgusunu ver."},
        {"refcode": "ABAYIO", "kind": "two_properties", "properties": ["Water Stability", "Thermal Stability"], "question": "Suda yapılan testte değiştiği, çevrim kabiliyetinin zayıf olduğu ve yaklaşık 200 °C'ye kadar kristalliğini koruduğu belirtilen yapı hangisidir? CSD kodunu ve iki kararlılık bulgusunu ver."},
        {"refcode": "BAVWED", "kind": "application_property", "property": "Water Stability", "application": "Photoluminescence", "question": "Isıl kararlılığı ve suda/organik çözücülerde çözünmemesi nedeniyle fotolüminesans malzemesi adayı olarak incelenen yapı hangisidir? Su kararlılığı ile uygulama durumunu ver."},
        {"refcode": "PIQMUZ", "kind": "application_property", "property": "Pore Volume", "application": "Hydrogen Storage", "question": "Küçük gözenekleri nedeniyle N2 ve H2'yi neredeyse hiç adsorplayamadığı belirtilen FIR yapısı hangisidir? Gözenek hacmini ve hidrojen depolama durumunu ver."},
        {"refcode": "NEYVAR", "kind": "application_only", "application": "Photoluminescence", "question": "Uyarılmış enerjinin Gd(III)'e aktarılamaması nedeniyle yalnız Zn-bağlayıcı kaynaklı geniş emisyon veren polimerin CSD kodu ve fotolüminesans durumu nedir?"},
        {"refcode": "DEPVUQ", "kind": "application_only", "application": "Sensors", "question": "Cu(I)-olefin komplekslerinin floresan sensör ve olefin ayırma kullanımından söz edilen kayıt hangisidir? CSD kodunu ve sensör uygulama durumunu ver."},
        {"refcode": "GELPUJ", "kind": "application_only", "application": "Magnetic Material", "question": "Bakır merkezleri arasında baskın antiferromanyetik etkileşimler ölçülen bileşiğin CSD kodu ve manyetik malzeme durumu nedir?"},
        {"refcode": "TIDVUZ", "kind": "application_property", "property": "Topology", "application": "Magnetic Material", "question": "Metal merkezleri arasında güçlü antiferromanyetik değişim gösteren ve 3B binodal ağ olarak tanımlanan yapı hangisidir? Topolojisini ve manyetik malzeme durumunu ver."},
        {"refcode": "ESIGES02", "kind": "application_only", "application": "Photoluminescence", "question": "Atık PET şişeden gelen bağlayıcıyla hazırlanıp metal aktivatörü olmadan beyaz/sarı-turuncu emisyon veren yapı hangisidir? CSD kodunu ve fotolüminesans durumunu ver."},
        {"refcode": "EQETAX", "kind": "two_properties", "properties": ["CO2 Uptake", "Methane Uptake"], "question": "273 K ve 1 bar koşulunda hem yüksek CO2 seçiciliği hem de 50.3 cm3 g−1 CH4 alımı bildirilen NJU yapısı hangisidir? CSD kodunu ve iki alım değerini ver."},
        {"refcode": "CUVVOG", "kind": "two_properties", "properties": ["BET Surface Area", "Pore Volume"], "question": "Aynı adsorpsiyon analizinde 1137 m2 g−1 BET alanı ve 0.47 cm3 g−1 gözenek hacmi verilen UTSA yapısı hangisidir? CSD kodunu ve iki değeri ver."},
        {"refcode": "DUPJAB", "kind": "two_properties", "properties": ["Pore Volume", "BET Surface Area"], "question": "Tam desolvasyon sonrası %54.9 serbest hacme sahip olup 196 K'de CO2 adsorpsiyonundan BET alanı hesaplanan FJU yapısı hangisidir? İki gözeneklilik değerini ver."},
        {"refcode": "SARMOO", "kind": "two_properties", "properties": ["Water Stability", "Thermal Stability"], "question": "Suda/organik çözücülerde çözünmeyen ve termogravimetrik analizde çok aşamalı kütle kaybı gösteren Eu yapısı hangisidir? Su ve termal kararlılık bulgularını ver."},
        {"refcode": "GIGBII", "kind": "application_only", "application": "Sensors", "question": "Sm, Eu, Tb ve Dy merkezli lüminesans şiddeti Tb > Eu > Dy > Sm sırasını veren lantanit kompleksinin CSD kodu ve sensör durumu nedir?"},
        {"refcode": "CAZXEJ", "kind": "two_properties", "properties": ["Topology", "Thermal Stability"], "question": "Cd merkezlerinin 5-bağlantılı düğüm kabul edildiği 3,5L2 topolojili ve yalnız 47 °C'ye kadar kararlı yapı hangisidir? CSD kodunu, topoloji ve termal kararlılık değerini ver."},
    ]

    for number, spec in enumerate(specs, start=1):
        refcode = spec["refcode"]
        record = demo[refcode]
        doi = clean(record.get("references", [""])[0])
        answer: dict[str, Any] = {"csd_refcode": refcode}
        evidence: list[str] = []
        kind = spec["kind"]
        if kind == "application_property":
            prop = demo_property(record, spec["property"])
            app = demo_application(record, spec["application"])
            answer.update(
                {
                    "property": spec["property"],
                    "property_value": clean(prop.get("value")),
                    "property_unit": clean(prop.get("units")),
                    "property_condition": clean(prop.get("condition")),
                    "application": spec["application"],
                    "application_status": clean(app.get("recommendation")),
                }
            )
            evidence.extend([prop.get("justification"), app.get("justification")])
        elif kind == "application_only":
            app = demo_application(record, spec["application"])
            answer.update({"application": spec["application"], "application_status": clean(app.get("recommendation"))})
            evidence.append(app.get("justification"))
        elif kind == "water_evidence":
            prop = demo_property(record, spec["property"])
            answer.update({"property": spec["property"], "property_value": clean(prop.get("value"))})
            evidence.append(prop.get("justification"))
        elif kind == "two_properties":
            for position, property_name in enumerate(spec["properties"], start=1):
                prop = demo_property(record, property_name)
                answer.update(
                    {
                        f"property_{position}": property_name,
                        f"value_{position}": clean(prop.get("value")),
                        f"unit_{position}": clean(prop.get("units")),
                        f"condition_{position}": clean(prop.get("condition")),
                    }
                )
                evidence.append(prop.get("justification"))
        elif kind == "all_applications":
            applications = [
                {
                    "application": clean(row.get("name")),
                    "status": clean(row.get("recommendation")),
                }
                for row in record.get("applications", [])
                if isinstance(row, dict) and clean(row.get("name"))
            ]
            answer["applications"] = applications
            evidence.extend(row.get("justification") for row in record.get("applications", []) if isinstance(row, dict))
        else:
            raise ValueError(f"Unknown semantic kind: {kind}")

        cases.append(
            case(
                f"S{number:03d}",
                CATEGORY_SEMANTIC,
                kind,
                spec["question"],
                answer,
                source_tables=["demo.experimental_properties", "demo.applications", "demo.synthesis"],
                refcodes=[refcode],
                dois=[doi],
                evidence=evidence,
                structured_plan="Search evidence text, then join its observation to the canonical MOF and DOI.",
                graphrag_method="local",
                unordered_fields=["applications"] if "applications" in answer else [],
                access_scope="text_only",
                structured_query={"operation": "no_structured_match"},
            )
        )


def build_payload() -> dict[str, Any]:
    sources = load_sources()
    alias_index = unique_alias_index(sources["aliases"])
    cases: list[dict[str, Any]] = []
    add_factoid_cases(cases, sources, alias_index)
    add_multihop_cases(cases, sources, alias_index)
    add_global_cases(cases, sources)
    add_semantic_cases(cases, sources)

    source_manifest = [
        {
            "name": name,
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(path),
        }
        for name, path in sorted(sources["paths"].items())
    ]
    payload = {
        "version": VERSION,
        "status": "frozen_test_set",
        "language": "tr",
        "question_count": len(cases),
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
            "same_questions_for_both_systems": True,
            "gold_is_source_derived": True,
            "structured_control_executes_query_spec_without_gold_values": True,
            "access_scopes": {
                "structured": "Answerable from typed nodes/relationships or normalized tables.",
                "hybrid": "Combines typed graph fields with literature-derived records.",
                "text_only": "Requires semantic retrieval over literature evidence; exact structured control must abstain.",
            },
            "prompt_tuning_on_test_questions_prohibited": True,
            "metrics": [
                "retrieval_recall_at_k",
                "field_precision_recall_f1",
                "numeric_accuracy",
                "set_exact_match",
                "doi_citation_accuracy",
                "schema_format_compliance_reported_separately",
            ],
            "fairness_note": (
                "A deterministic structured answer is an oracle/control, not a fair final-answer "
                "comparison with an LLM. The fair comparison must feed each system's retrieved "
                "evidence to the same LLM, prompt, temperature and output schema; the oracle is "
                "reported separately."
            ),
            "paper_system_limitation": (
                "The paper's complete Neo4j/LLM-to-Cypher graph is not public. The local "
                "structured control is therefore not claimed to reproduce the paper's QA accuracy."
            ),
        },
        "sources": source_manifest,
        "cases_sha256": canonical_json_sha256(cases),
        "cases": cases,
    }
    validate_payload(payload)
    return payload


def validate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise ValueError("cases must be a list")
    distribution = Counter(str(row.get("category")) for row in cases)
    if distribution != Counter(EXPECTED_DISTRIBUTION):
        raise ValueError(f"Wrong category distribution: {distribution}")
    if len(cases) != 150:
        raise ValueError(f"Expected 150 questions, found {len(cases)}")
    ids = [str(row.get("id")) for row in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Question IDs are not unique")
    questions = [normalize_text(row.get("question")) for row in cases]
    if len(questions) != len(set(questions)):
        raise ValueError("Question texts are not unique")
    if any(not row.get("expected") for row in cases):
        raise ValueError("Every question must have a non-empty expected answer")
    valid_scopes = {"structured", "hybrid", "text_only"}
    if any(row.get("access_scope") not in valid_scopes for row in cases):
        raise ValueError("Every question must declare a valid access_scope")
    if any(not row.get("query_plan", {}).get("structured_query") for row in cases):
        raise ValueError("Every question must declare a structured_query operation")
    expected_hash = canonical_json_sha256(cases)
    if payload.get("cases_sha256") != expected_hash:
        raise ValueError("cases_sha256 mismatch")
    if set(payload.get("distribution", {})) != set(EXPECTED_DISTRIBUTION):
        raise ValueError("Distribution metadata has unexpected categories")
    return {
        "valid": True,
        "version": payload.get("version"),
        "question_count": len(cases),
        "distribution": dict(distribution),
        "cases_sha256": expected_hash,
    }


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# 150 Soruluk MOF Knowledge Graph–GraphRAG Karşılaştırma Seti",
        "",
        "Bu liste dondurulmuş test setidir. Sorular iki sisteme de aynı biçimde sorulmalıdır; test sorularına bakarak prompt ayarı yapılmamalıdır.",
        "",
        "## Dağılım",
        "",
        "| Kategori | Soru sayısı |",
        "|---|---:|",
        f"| Doğrudan özellik / nokta arama | {payload['distribution'][CATEGORY_FACTOID]} |",
        f"| Çok aşamalı / ilişkisel arama | {payload['distribution'][CATEGORY_MULTIHOP]} |",
        f"| Küresel / topluluk / trend | {payload['distribution'][CATEGORY_GLOBAL]} |",
        f"| Bulanık / anlamsal / serbest metin | {payload['distribution'][CATEGORY_SEMANTIC]} |",
        f"| **Toplam** | **{payload['question_count']}** |",
        "",
        "Not: Aşağıdaki cevap anahtarı insan denetimi içindir. Sistemlere yalnız `question` alanı verilmelidir.",
        "",
    ]
    category_titles = {
        CATEGORY_FACTOID: "1. Doğrudan Özellik / Nokta Arama",
        CATEGORY_MULTIHOP: "2. Çok Aşamalı / İlişkisel Arama",
        CATEGORY_GLOBAL: "3. Küresel / Topluluk Düzeyi / Trend",
        CATEGORY_SEMANTIC: "4. Bulanık / Anlamsal / Serbest Metin",
    }
    for category in EXPECTED_DISTRIBUTION:
        lines.extend([f"## {category_titles[category]}", ""])
        for row in [item for item in payload["cases"] if item["category"] == category]:
            answer = json.dumps(row["expected"], ensure_ascii=False, sort_keys=True)
            lines.extend(
                [
                    f"### {row['id']} — {row['subcategory']}",
                    "",
                    f"**Soru:** {row['question']}",
                    "",
                    f"**Cevap anahtarı:** `{answer}`",
                    "",
                ]
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_questions_only_markdown(payload: dict[str, Any], path: Path) -> None:
    """Write the evaluator input without exposing any gold answer or evidence."""

    lines = [
        "# 150 Soruluk MOF Karşılaştırma Testi — Yalnız Sorular",
        "",
        "Bu dosya sistemlere verilecek soru metinlerini içerir. Cevap anahtarı içermez.",
        "",
    ]
    category_titles = {
        CATEGORY_FACTOID: "1. Doğrudan Özellik / Nokta Arama (38)",
        CATEGORY_MULTIHOP: "2. Çok Aşamalı / İlişkisel Arama (45)",
        CATEGORY_GLOBAL: "3. Küresel / Topluluk Düzeyi / Trend (45)",
        CATEGORY_SEMANTIC: "4. Bulanık / Anlamsal / Serbest Metin (22)",
    }
    for category in EXPECTED_DISTRIBUTION:
        lines.extend([f"## {category_titles[category]}", ""])
        for row in [item for item in payload["cases"] if item["category"] == category]:
            lines.extend([f"{row['id']}. {row['question']}", ""])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate() -> dict[str, Any]:
    payload = build_payload()
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_markdown(payload, OUTPUT_MD)
    write_questions_only_markdown(payload, OUTPUT_QUESTIONS_MD)
    return validate_payload(payload)


def validate_file(path: Path = OUTPUT_JSON) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = validate_payload(payload)
    current = build_payload()
    if payload["cases_sha256"] != current["cases_sha256"]:
        raise ValueError("Frozen questions no longer match their source-derived rebuild")
    for expected, rebuilt in zip(payload["sources"], current["sources"], strict=True):
        if expected != rebuilt:
            raise ValueError(f"Source provenance changed: {expected.get('name')}")
    result["source_rebuild_match"] = True
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "validate", "summary"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "generate":
        result = generate()
    elif args.command == "validate":
        result = validate_file()
    else:
        payload = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        result = {
            "version": payload["version"],
            "question_count": payload["question_count"],
            "distribution": payload["distribution"],
            "data_scope": payload["data_scope"],
            "cases_sha256": payload["cases_sha256"],
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
