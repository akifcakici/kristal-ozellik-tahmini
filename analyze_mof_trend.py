"""Create repeated-stratified accuracy trends from a completed MOF comparison."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEFAULT_COMPARISON = RESULTS / "mof_600_fair_v6_600_comparison.json"
SAMPLE_SIZES = [30, 50, 100, 150, 250, 350, 500, 600]
SAMPLE_SIZES_1100 = [30, 50, 100, 150, 250, 350, 500, 600, 750, 900, 1100]
SYSTEMS = ["structured_context_qwen", "graphrag_context_qwen"]
SYSTEM_LABELS = {
    "structured_context_qwen": "Yapılandırılmış sorgu kontrolü",
    "graphrag_context_qwen": "GraphRAG",
}
SYSTEM_COLORS = {
    "structured_context_qwen": "#d97706",
    "graphrag_context_qwen": "#2563eb",
}


def percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def summarize(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": sum(values) / len(values),
        "lower_95": percentile(values, 0.025),
        "upper_95": percentile(values, 0.975),
    }


def allocate_strata(total: int, counts: Mapping[str, int]) -> dict[str, int]:
    population = sum(counts.values())
    if total > population:
        raise ValueError(f"Sample {total} exceeds population {population}")
    raw = {key: total * count / population for key, count in counts.items()}
    allocation = {key: min(counts[key], math.floor(value)) for key, value in raw.items()}
    remaining = total - sum(allocation.values())
    order = sorted(
        counts,
        key=lambda key: (-(raw[key] - math.floor(raw[key])), key),
    )
    while remaining:
        progressed = False
        for key in order:
            if allocation[key] < counts[key]:
                allocation[key] += 1
                remaining -= 1
                progressed = True
                if not remaining:
                    break
        if not progressed:
            raise RuntimeError("Could not complete stratum allocation")
    return allocation


def stratified_sample_ids(
    cases: Sequence[Mapping[str, Any]], sample_size: int, seed: int
) -> list[str]:
    strata: dict[str, list[str]] = defaultdict(list)
    for row in cases:
        key = f"{row['category']}|{row.get('access_scope', 'structured')}"
        strata[key].append(str(row["id"]))
    allocation = allocate_strata(sample_size, {key: len(value) for key, value in strata.items()})
    rng = random.Random(seed)
    selected: list[str] = []
    for key in sorted(strata):
        selected.extend(rng.sample(sorted(strata[key]), allocation[key]))
    return sorted(selected)


def sample_metrics(rows: Mapping[str, Mapping[str, Any]], ids: Iterable[str]) -> dict[str, float]:
    chosen = [rows[case_id] for case_id in ids]
    exact = sum(bool(row["exact"]) for row in chosen) / len(chosen)
    correct_fields = sum(int(row["correct_fields"]) for row in chosen)
    field_count = sum(int(row["field_count"]) for row in chosen)
    return {
        "exact_accuracy": exact,
        "field_accuracy": correct_fields / field_count if field_count else math.nan,
    }


def build_trend(payload: Mapping[str, Any], repeats: int, seed: int) -> dict[str, Any]:
    question_count = int(payload["question_count"])
    if question_count not in {600, 1100}:
        raise ValueError("Trend analysis expects a completed 600- or 1100-question result")
    sample_sizes = SAMPLE_SIZES if question_count == 600 else SAMPLE_SIZES_1100
    missing = [system for system in SYSTEMS if system not in payload["systems"]]
    if missing:
        raise ValueError(f"Comparison is missing systems: {missing}")
    system_rows = {
        system: {row["id"]: row for row in payload["systems"][system]["cases"]}
        for system in SYSTEMS
    }
    reference_cases = payload["systems"][SYSTEMS[0]]["cases"]
    all_ids = sorted(row["id"] for row in reference_cases)
    ordered_ids = [str(row["id"]) for row in reference_cases]
    points: list[dict[str, Any]] = []
    cumulative_points: list[dict[str, Any]] = []
    for size in sample_sizes:
        iterations = 1 if size == len(all_ids) else repeats
        collected = {
            system: {"exact_accuracy": [], "field_accuracy": []}
            for system in SYSTEMS
        }
        deltas: list[float] = []
        for repeat in range(iterations):
            ids = all_ids if size == len(all_ids) else stratified_sample_ids(
                reference_cases, size, seed + size * 100_003 + repeat
            )
            metrics = {
                system: sample_metrics(system_rows[system], ids)
                for system in SYSTEMS
            }
            for system in SYSTEMS:
                for metric in collected[system]:
                    collected[system][metric].append(metrics[system][metric])
            deltas.append(
                metrics["graphrag_context_qwen"]["exact_accuracy"]
                - metrics["structured_context_qwen"]["exact_accuracy"]
            )
        points.append(
            {
                "sample_size": size,
                "repeats": iterations,
                "systems": {
                    system: {
                        metric: summarize(values)
                        for metric, values in collected[system].items()
                    }
                    for system in SYSTEMS
                },
                "graphrag_minus_structured_exact": summarize(deltas),
            }
        )
        cumulative_metrics = {
            system: sample_metrics(system_rows[system], ordered_ids[:size])
            for system in SYSTEMS
        }
        cumulative_delta = (
            cumulative_metrics["graphrag_context_qwen"]["exact_accuracy"]
            - cumulative_metrics["structured_context_qwen"]["exact_accuracy"]
        )
        cumulative_points.append({
            "sample_size": size,
            "repeats": 1,
            "systems": {
                system: {
                    metric: summarize([value])
                    for metric, value in cumulative_metrics[system].items()
                }
                for system in SYSTEMS
            },
            "graphrag_minus_structured_exact": summarize([cumulative_delta]),
        })
    return {
        "schema_version": "1.1",
        "source_comparison": payload.get("benchmark"),
        "question_count": payload["question_count"],
        "benchmark_cases_sha256": payload["benchmark_cases_sha256"],
        "model": payload["model"],
        "sampling": {
            "method": "repeated stratified subsampling without replacement",
            "strata": ["category", "access_scope"],
            "seed": seed,
            "default_repeats": repeats,
            "sample_sizes": sample_sizes,
        },
        "points": points,
        "cumulative_sampling": {
            "method": "frozen benchmark order cumulative prefix",
            "sample_sizes": sample_sizes,
            "interpretation": "Shows the direction as newly introduced question families enter the benchmark; composition is intentionally allowed to change.",
        },
        "cumulative_points": cumulative_points,
        "full_category_results": {
            system: payload["systems"][system]["by_category"] for system in SYSTEMS
        },
    }


def write_csv(trend: Mapping[str, Any], path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for mode, point_key in (("stratified", "points"), ("cumulative", "cumulative_points")):
        for point in trend[point_key]:
            for system in SYSTEMS:
                exact = point["systems"][system]["exact_accuracy"]
                field = point["systems"][system]["field_accuracy"]
                rows.append({
                    "mode": mode,
                    "sample_size": point["sample_size"],
                    "repeats": point["repeats"],
                    "system": system,
                    "exact_mean": exact["mean"],
                    "exact_lower_95": exact["lower_95"],
                    "exact_upper_95": exact["upper_95"],
                    "field_mean": field["mean"],
                    "field_lower_95": field["lower_95"],
                    "field_upper_95": field["upper_95"],
                })
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def svg_chart(
    trend: Mapping[str, Any],
    *,
    point_key: str = "points",
    subtitle: str = "Dengeli tekrarlı alt örnekleme; hata çubukları %95 aralığı gösterir",
) -> str:
    width, height = 1040, 640
    left, right, top, bottom = 90, 35, 65, 90
    plot_w, plot_h = width - left - right, height - top - bottom
    points = trend[point_key]

    def x(index: int) -> float:
        return left + index * plot_w / (len(points) - 1)

    def y(value: float) -> float:
        return top + (1 - value) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="520" y="32" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700">Soru Sayısı Arttıkça Doğruluk Trendi</text>',
        f'<text x="520" y="53" text-anchor="middle" font-family="Arial" font-size="13" fill="#475569">{subtitle}</text>',
    ]
    for tick in range(0, 101, 10):
        yy = y(tick / 100)
        lines.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{left-12}" y="{yy+5:.1f}" text-anchor="end" font-family="Arial" font-size="12" fill="#475569">{tick}%</text>')
    for index, point in enumerate(points):
        xx = x(index)
        lines.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{height-bottom}" stroke="#f1f5f9"/>')
        lines.append(f'<text x="{xx:.1f}" y="{height-bottom+28}" text-anchor="middle" font-family="Arial" font-size="12">{point["sample_size"]}</text>')
    lines.append(f'<text x="520" y="{height-25}" text-anchor="middle" font-family="Arial" font-size="14">Soru sayısı (N)</text>')
    lines.append(f'<text x="24" y="{top+plot_h/2}" transform="rotate(-90 24 {top+plot_h/2})" text-anchor="middle" font-family="Arial" font-size="14">Kanonik tam cevap doğruluğu</text>')

    for legend_index, system in enumerate(SYSTEMS):
        color = SYSTEM_COLORS[system]
        coords: list[str] = []
        for index, point in enumerate(points):
            stats = point["systems"][system]["exact_accuracy"]
            xx, yy = x(index), y(stats["mean"])
            low, high = y(stats["lower_95"]), y(stats["upper_95"])
            coords.append(f"{xx:.1f},{yy:.1f}")
            lines.append(f'<line x1="{xx:.1f}" y1="{high:.1f}" x2="{xx:.1f}" y2="{low:.1f}" stroke="{color}" stroke-width="2" opacity="0.65"/>')
            lines.append(f'<line x1="{xx-5:.1f}" y1="{high:.1f}" x2="{xx+5:.1f}" y2="{high:.1f}" stroke="{color}"/>')
            lines.append(f'<line x1="{xx-5:.1f}" y1="{low:.1f}" x2="{xx+5:.1f}" y2="{low:.1f}" stroke="{color}"/>')
        lines.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="3"/>')
        for coord in coords:
            xx, yy = coord.split(",")
            lines.append(f'<circle cx="{xx}" cy="{yy}" r="5" fill="{color}" stroke="white" stroke-width="2"/>')
        lx = left + 20 + legend_index * 330
        lines.append(f'<line x1="{lx}" y1="{height-55}" x2="{lx+32}" y2="{height-55}" stroke="{color}" stroke-width="4"/>')
        lines.append(f'<text x="{lx+42}" y="{height-50}" font-family="Arial" font-size="13">{SYSTEM_LABELS[system]}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def trend_table(lines: list[str], points: Sequence[Mapping[str, Any]]) -> None:
    lines.extend(["| N | Yapılandırılmış kontrol | GraphRAG | Fark |", "|---:|---:|---:|---:|"])
    for point in points:
        structured = point["systems"]["structured_context_qwen"]["exact_accuracy"]
        graphrag = point["systems"]["graphrag_context_qwen"]["exact_accuracy"]
        delta = point["graphrag_minus_structured_exact"]
        lines.append(
            f"| {point['sample_size']} | {percent(structured['mean'])} "
            f"[{percent(structured['lower_95'])}, {percent(structured['upper_95'])}] | "
            f"{percent(graphrag['mean'])} [{percent(graphrag['lower_95'])}, {percent(graphrag['upper_95'])}] | "
            f"{percent(delta['mean'])} |"
        )


def write_markdown(
    trend: Mapping[str, Any],
    path: Path,
    stratified_svg_name: str,
    cumulative_svg_name: str,
) -> None:
    question_count = int(trend["question_count"])
    lines = [
        f"# {question_count} Soruluk MOF Doğruluk Trend Analizi",
        "",
        "## Kümülatif gerçek trend",
        "",
        f"![Kümülatif doğruluk trendi]({cumulative_svg_name})",
        "",
    ]
    trend_table(lines, trend["cumulative_points"])
    lines.extend([
        "",
        "Kümülatif tablo dondurulmuş soru sırasını kullanır; yeni soru aileleri eklendikçe soru bileşiminin değişmesine özellikle izin verir.",
        "",
        "## Dengeli alt örneklem trendi",
        "",
        f"![Dengeli doğruluk trendi]({stratified_svg_name})",
        "",
    ])
    trend_table(lines, trend["points"])
    lines.extend([
        "",
        f"Dengeli aralıklar kategori ve kanıt türü oranları korunarak yapılan tekrarlı alt örneklemelerden elde edilmiştir. N={question_count} satırı tam veri kümesinin tek gözlemidir. Yapılandırılmış kontrol gerçek Neo4j/Knowledge Graph uygulaması değildir.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--output-prefix", default="mof_600_fair_v6_600_trend")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    trend = build_trend(comparison, args.repeats, args.seed)
    RESULTS.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS / f"{args.output_prefix}.json"
    csv_path = RESULTS / f"{args.output_prefix}.csv"
    svg_path = RESULTS / f"{args.output_prefix}.svg"
    cumulative_svg_path = RESULTS / f"{args.output_prefix}_cumulative.svg"
    md_path = RESULTS / f"{args.output_prefix}.md"
    json_path.write_text(json.dumps(trend, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(trend, csv_path)
    svg_path.write_text(svg_chart(trend), encoding="utf-8")
    cumulative_svg_path.write_text(
        svg_chart(
            trend,
            point_key="cumulative_points",
            subtitle="Dondurulmuş soru sırası; yeni soru aileleri girdikçe bileşim değişebilir",
        ),
        encoding="utf-8",
    )
    write_markdown(trend, md_path, svg_path.name, cumulative_svg_path.name)
    print(json.dumps({"json": str(json_path), "csv": str(csv_path), "svg": str(svg_path), "cumulative_svg": str(cumulative_svg_path), "report": str(md_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
