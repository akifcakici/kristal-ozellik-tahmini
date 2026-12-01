"""Leakage-free deterministic entity linking for the MOF GraphRAG index.

Vector retrieval is useful for semantic questions, but it is not the right tool
for resolving exact chemical names or CSD identifiers.  This module builds a
small dictionary from the same alias/refcode tables used to construct the graph
and turns exact mentions into GraphRAG seed entities.

The linker deliberately does *not* read benchmark questions, expected answers,
property values, or community reports.  It also performs no fuzzy matching:
unknown names remain unknown and an ambiguous published alias retains every
canonical CSD target.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd


# The public mapping has four known typographical variants.  These are the same
# source-normalization corrections used by expanded_pipeline.py; callers can
# replace or extend them when loading another release.
DEFAULT_REFCODE_CORRECTIONS: Mapping[str, str] = {
    "EMUYA": "EMUYAM",
    "OWZEW01": "OWEZEW01",
    "IPWOA": "IPOWOA",
    "OPCUY": "OPUCUY",
}

REFCODE_PATTERN = re.compile(r"[A-Z]{6}(?:\d{2})?\Z")
REFCODE_MENTION_PATTERN = re.compile(
    # Five-letter forms are considered only because the public source contains
    # a small explicit correction map.  Validation against known_refcodes below
    # prevents arbitrary five-letter words from becoming entities.
    r"(?<![A-Za-z0-9])([A-Za-z]{5,6}(?:\d{2})?)(?![A-Za-z0-9])"
)

# ASCII apostrophes are common inside chemical aliases (for example 4,4'-bpy).
# Candidate generation therefore considers every delimiter pair and later keeps
# only maximal spans that exactly occur in the alias dictionary.
SAME_QUOTE_DELIMITERS = ("'", '"', "`")
PAIRED_QUOTE_DELIMITERS = (("‘", "’"), ("“", "”"), ("«", "»"))


def normalize_alias(value: object) -> str:
    """Return a conservative Unicode/case/whitespace key for an alias.

    NFKC safely unifies compatibility forms such as the micro sign ``µ`` and
    Greek ``μ``.  Punctuation is otherwise preserved, so ``MOF-5`` never
    silently becomes a match for ``MOF-50``.
    """

    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return re.sub(r"\s+", " ", text).strip().casefold()


def normalize_refcode(
    value: object, corrections: Mapping[str, str] = DEFAULT_REFCODE_CORRECTIONS
) -> str:
    """Normalize and validate a canonical CSD refcode."""

    refcode = re.sub(r"\s+", "", str(value)).upper()
    refcode = corrections.get(refcode, refcode)
    if not REFCODE_PATTERN.fullmatch(refcode):
        return ""
    return refcode


@dataclass(frozen=True)
class EntityMention:
    """One exact question mention and its canonical graph targets."""

    kind: str
    surface: str
    normalized: str
    start: int
    end: int
    canonical_refcodes: tuple[str, ...]

    @property
    def ambiguous(self) -> bool:
        return len(self.canonical_refcodes) > 1

    @property
    def graph_seed_titles(self) -> tuple[str, ...]:
        return tuple(f"MOF::{refcode}" for refcode in self.canonical_refcodes)


@dataclass(frozen=True)
class LinkResult:
    """Complete deterministic linking result for one question."""

    question: str
    mentions: tuple[EntityMention, ...]

    @property
    def matched(self) -> bool:
        return bool(self.mentions)

    @property
    def canonical_refcodes(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    refcode
                    for mention in self.mentions
                    for refcode in mention.canonical_refcodes
                }
            )
        )

    @property
    def graph_seed_titles(self) -> tuple[str, ...]:
        return tuple(f"MOF::{refcode}" for refcode in self.canonical_refcodes)

    @property
    def ambiguous(self) -> bool:
        return any(mention.ambiguous for mention in self.mentions)

    def to_hint(self) -> str:
        """Render a retrieval-only hint suitable for appending to a query.

        The hint names graph seeds and the ALIAS_OF expansion rule; it never
        supplies a requested property value or claims that a seed is an answer.
        """

        if not self.mentions:
            return ""

        lines = [
            "[DETERMINISTIC ENTITY-LINKING HINT — retrieval seeds only]",
            "These exact dictionary matches identify graph seeds; they do not "
            "establish the answer or any property value.",
        ]
        for mention in self.mentions:
            surface = json.dumps(mention.surface, ensure_ascii=False)
            targets = ", ".join(mention.graph_seed_titles)
            if mention.kind == "alias":
                qualifier = (
                    " The alias is ambiguous: retrieve every target and keep "
                    "their evidence separate."
                    if mention.ambiguous
                    else ""
                )
                lines.append(
                    f"- Exact quoted alias {surface}; follow ALIAS_OF to: "
                    f"{targets}.{qualifier}"
                )
            else:
                lines.append(f"- Exact known CSD refcode {surface}: {targets}.")
        lines.append(
            "Use only facts supported by the retrieved neighborhoods. Do not "
            "invent a match when the evidence is absent."
        )
        return "\n".join(lines)

    def augment_query(self) -> str:
        """Return the original question followed by the retrieval hint."""

        hint = self.to_hint()
        return self.question if not hint else f"{self.question}\n\n{hint}"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation for logs and tests."""

        return {
            "question": self.question,
            "matched": self.matched,
            "ambiguous": self.ambiguous,
            "canonical_refcodes": list(self.canonical_refcodes),
            "graph_seed_titles": list(self.graph_seed_titles),
            "mentions": [
                {
                    **asdict(mention),
                    "canonical_refcodes": list(mention.canonical_refcodes),
                    "graph_seed_titles": list(mention.graph_seed_titles),
                    "ambiguous": mention.ambiguous,
                }
                for mention in self.mentions
            ],
            "hint": self.to_hint(),
            "augmented_query": self.augment_query(),
        }


class EntityLinker:
    """Resolve exact quoted aliases and known CSD refcodes in questions."""

    def __init__(
        self,
        alias_to_refcodes: Mapping[str, Iterable[str]],
        known_refcodes: Iterable[str] = (),
        *,
        corrections: Mapping[str, str] = DEFAULT_REFCODE_CORRECTIONS,
    ) -> None:
        self.corrections = dict(corrections)
        aliases: dict[str, set[str]] = defaultdict(set)
        refcodes: set[str] = set()

        for alias, raw_targets in alias_to_refcodes.items():
            alias_key = normalize_alias(alias)
            if not alias_key:
                continue
            for raw_target in raw_targets:
                target = normalize_refcode(raw_target, self.corrections)
                if target:
                    aliases[alias_key].add(target)
                    refcodes.add(target)

        for raw_refcode in known_refcodes:
            refcode = normalize_refcode(raw_refcode, self.corrections)
            if refcode:
                refcodes.add(refcode)

        self.alias_to_refcodes: dict[str, tuple[str, ...]] = {
            key: tuple(sorted(targets)) for key, targets in aliases.items()
        }
        self.known_refcodes = frozenset(refcodes)

    @classmethod
    def from_files(
        cls,
        aliases_path: str | Path,
        refcodes_path: str | Path | None = None,
        *,
        corrections: Mapping[str, str] = DEFAULT_REFCODE_CORRECTIONS,
    ) -> "EntityLinker":
        """Load either normalized Parquet tables or the public raw CSV.

        Supported alias schemas:

        * normalized: ``alias`` and ``refcode``;
        * public raw mapping: ``MOF Name`` and ``Ref Code`` (``<|>`` split).

        The optional refcode table may contain ``refcode``, ``CSD code``,
        ``Ref Code``, or ``original_refcode``.  Supplying normalized
        ``mofs.parquet`` adds computational-only structures that have no alias.
        """

        aliases_frame = _read_table(Path(aliases_path))
        alias_column, target_column, split_raw_names = _alias_schema(aliases_frame)
        alias_targets: dict[str, set[str]] = defaultdict(set)

        for alias_value, target_value in aliases_frame[
            [alias_column, target_column]
        ].itertuples(index=False, name=None):
            if pd.isna(alias_value) or pd.isna(target_value):
                continue
            aliases = (
                str(alias_value).split("<|>")
                if split_raw_names
                else [str(alias_value)]
            )
            for alias in aliases:
                if normalize_alias(alias):
                    alias_targets[alias].add(str(target_value))

        known_refcodes: list[str] = [
            target for targets in alias_targets.values() for target in targets
        ]
        if refcodes_path is not None:
            refcodes_frame = _read_table(Path(refcodes_path))
            refcode_column = _refcode_column(refcodes_frame)
            known_refcodes.extend(
                str(value)
                for value in refcodes_frame[refcode_column]
                if not pd.isna(value)
            )

        return cls(
            alias_targets,
            known_refcodes,
            corrections=corrections,
        )

    def link(self, question: str) -> LinkResult:
        """Link exact mentions without fuzzy or semantic fallback."""

        if not isinstance(question, str):
            raise TypeError("question must be a string")

        alias_mentions = self._link_quoted_aliases(question)
        refcode_mentions = self._link_refcodes(question)
        mentions = _deduplicate_mentions(alias_mentions + refcode_mentions)
        return LinkResult(question=question, mentions=tuple(mentions))

    def _link_quoted_aliases(self, question: str) -> list[EntityMention]:
        candidates: list[EntityMention] = []
        for surface, start, end in _quoted_candidates(question):
            key = normalize_alias(surface)
            targets = self.alias_to_refcodes.get(key)
            if targets:
                candidates.append(
                    EntityMention(
                        kind="alias",
                        surface=surface,
                        normalized=key,
                        start=start,
                        end=end,
                        canonical_refcodes=targets,
                    )
                )

        # A real alias can contain apostrophes.  When both the full alias and a
        # nested fragment happen to be valid dictionary keys, retain the maximal
        # quoted span to avoid accidental partial linking.
        maximal: list[EntityMention] = []
        for candidate in sorted(
            candidates, key=lambda item: (item.start, -(item.end - item.start))
        ):
            if any(
                other.start <= candidate.start
                and candidate.end <= other.end
                and (other.start, other.end) != (candidate.start, candidate.end)
                for other in candidates
            ):
                continue
            maximal.append(candidate)
        return maximal

    def _link_refcodes(self, question: str) -> list[EntityMention]:
        mentions: list[EntityMention] = []
        for match in REFCODE_MENTION_PATTERN.finditer(question):
            surface = match.group(1)
            refcode = normalize_refcode(surface, self.corrections)
            if refcode not in self.known_refcodes:
                continue

            # Uppercase CSD codes are already explicit identifiers.  Lowercase
            # six-letter words are accepted only when immediately identified as
            # a CSD/refcode, preventing ordinary prose from becoming a match.
            context = question[max(0, match.start() - 24) : match.start()]
            explicit_context = re.search(
                r"(?:\bCSD\b|\brefcode\b|\bref\s+code\b)\s*[:#=-]?\s*$",
                context,
                flags=re.IGNORECASE,
            )
            if surface != surface.upper() and explicit_context is None:
                continue

            mentions.append(
                EntityMention(
                    kind="csd_refcode",
                    surface=surface,
                    normalized=refcode,
                    start=match.start(1),
                    end=match.end(1),
                    canonical_refcodes=(refcode,),
                )
            )
        return mentions

    @property
    def stats(self) -> dict[str, int]:
        """Summarize the loaded dictionary without exposing source rows."""

        return {
            "alias_keys": len(self.alias_to_refcodes),
            "known_refcodes": len(self.known_refcodes),
            "ambiguous_alias_keys": sum(
                len(targets) > 1 for targets in self.alias_to_refcodes.values()
            ),
        }


def _read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.casefold()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".csv", ".tsv"}:
        separator = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False)
    raise ValueError(f"Unsupported table format: {path.suffix}")


def _alias_schema(frame: pd.DataFrame) -> tuple[str, str, bool]:
    columns = {str(column).casefold(): str(column) for column in frame.columns}
    if "alias" in columns and "refcode" in columns:
        return columns["alias"], columns["refcode"], False
    if "mof name" in columns and "ref code" in columns:
        return columns["mof name"], columns["ref code"], True
    raise ValueError(
        "Alias table must contain either alias/refcode or MOF Name/Ref Code columns"
    )


def _refcode_column(frame: pd.DataFrame) -> str:
    columns = {str(column).casefold(): str(column) for column in frame.columns}
    for candidate in ("refcode", "csd code", "ref code", "original_refcode"):
        if candidate in columns:
            return columns[candidate]
    raise ValueError(
        "Refcode table must contain refcode, CSD code, Ref Code, or original_refcode"
    )


def _quoted_candidates(question: str) -> list[tuple[str, int, int]]:
    """Yield every non-empty possible quoted span in source order."""

    candidates: set[tuple[str, int, int]] = set()

    for delimiter in SAME_QUOTE_DELIMITERS:
        positions = [index for index, char in enumerate(question) if char == delimiter]
        for left_index, left in enumerate(positions):
            for right in positions[left_index + 1 :]:
                _add_quoted_candidate(candidates, question, left + 1, right)

    for opener, closer in PAIRED_QUOTE_DELIMITERS:
        starts = [index for index, char in enumerate(question) if char == opener]
        ends = [index for index, char in enumerate(question) if char == closer]
        for left in starts:
            for right in ends:
                if left < right:
                    _add_quoted_candidate(candidates, question, left + 1, right)

    return sorted(candidates, key=lambda item: (item[1], item[2]))


def _add_quoted_candidate(
    output: set[tuple[str, int, int]], question: str, start: int, end: int
) -> None:
    raw = question[start:end]
    left_trim = len(raw) - len(raw.lstrip())
    right_trim = len(raw) - len(raw.rstrip())
    clean_start = start + left_trim
    clean_end = end - right_trim
    if clean_start >= clean_end or clean_end - clean_start > 1000:
        return
    output.add((question[clean_start:clean_end], clean_start, clean_end))


def _deduplicate_mentions(mentions: Sequence[EntityMention]) -> list[EntityMention]:
    output: list[EntityMention] = []
    seen: set[tuple[object, ...]] = set()
    for mention in sorted(mentions, key=lambda item: (item.start, item.end, item.kind)):
        key = (
            mention.kind,
            mention.start,
            mention.end,
            mention.canonical_refcodes,
        )
        if key not in seen:
            output.append(mention)
            seen.add(key)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve exact MOF aliases/CSD refcodes into GraphRAG seeds."
    )
    parser.add_argument("question", help="Question to link")
    parser.add_argument(
        "--aliases",
        type=Path,
        default=Path("mof_graphrag_expanded/output/normalized/aliases.parquet"),
        help="Normalized aliases Parquet or raw MOF mapping CSV",
    )
    parser.add_argument(
        "--refcodes",
        type=Path,
        default=Path("mof_graphrag_expanded/output/normalized/mofs.parquet"),
        help="Optional table containing the full canonical CSD set",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    linker = EntityLinker.from_files(args.aliases, args.refcodes)
    print(json.dumps(linker.link(args.question).to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
