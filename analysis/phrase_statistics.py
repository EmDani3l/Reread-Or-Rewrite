"""Versioned match evidence, phrase statistics and aligned comparison rows."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from .linguistic_statistics import GrammarStatistics
from .measures import FrequencyUnit, percentage
from .occurrences import OccurrenceTable, occurrence_table
from .passage import ProcessedPassage
from .pattern_definitions import PATTERNS, PATTERN_VERSION, PatternRule
from .phrase_definitions import PHRASES, PHRASE_VERSION, PhraseRule
from .phrase_matching import Match, Word, prepare_words
from .phrases import match_phrases
from .sentence_patterns import match_patterns


@dataclass(frozen=True)
class FamilyStatistics:
    key: str
    category: str
    label: str
    matches: tuple[Match, ...]
    variants: OccurrenceTable
    sentence_count: int

    @property
    def count(self) -> int:
        return len(self.matches)

    def rate(self, unit: FrequencyUnit = "raw") -> int | float | None:
        return self.variants.rate(unit=unit)

    @property
    def distinct_variants(self) -> int:
        return len(self.variants.rows)

    @property
    def opening_count(self) -> int:
        return sum(m.sentence_opening for m in self.matches)

    @property
    def sentence_coverage(self) -> float | None:
        return percentage(len({i for m in self.matches for i in m.sentence_indices}),
                          self.sentence_count)


@dataclass(frozen=True)
class MatchSummary:
    matches: tuple[Match, ...]
    entries: tuple[FamilyStatistics, ...]
    counts: OccurrenceTable
    categories: OccurrenceTable
    openings: OccurrenceTable
    covered_sentences: tuple[int, ...]
    sentence_count: int

    @property
    def total(self) -> int:
        return self.counts.total

    @property
    def distinct(self) -> int:
        return len(self.counts.rows)

    @property
    def most_frequent(self) -> str | None:
        return self.counts.rows[0][0] if self.counts.rows else None

    @property
    def top_category(self) -> str | None:
        return self.categories.rows[0][0] if self.categories.rows else None

    @property
    def sentence_coverage(self) -> float | None:
        return percentage(len(self.covered_sentences), self.sentence_count)

    def entry(self, key: str) -> FamilyStatistics:
        """Known but unused rules have explicit zero-valued entries."""
        for item in self.entries:
            if item.key == key:
                return item
        raise KeyError(key)


@dataclass(frozen=True)
class PhraseStatistics:
    fixed: MatchSummary
    patterns: MatchSummary
    phrase_version: str = PHRASE_VERSION
    pattern_version: str = PATTERN_VERSION


@dataclass(frozen=True)
class ComparisonRow:
    key: str
    category: str
    label: str
    cells: tuple[FamilyStatistics, ...]

    def values(self, unit: FrequencyUnit = "raw") -> tuple[int | float | None, ...]:
        return tuple(entry.rate(unit) for entry in self.cells)


def comparison_rows(
    reports: Iterable[PhraseStatistics], kind: Literal["fixed", "patterns"] = "fixed",
    *, include_unused: bool = False,
) -> tuple[ComparisonRow, ...]:
    """Align by catalogue position, preserving input order and repeated passages."""
    if kind not in {"fixed", "patterns"}:
        raise ValueError("Expected fixed or patterns.")
    tables = []
    for report in reports:
        if (report.phrase_version, report.pattern_version) != (PHRASE_VERSION, PATTERN_VERSION):
            raise ValueError("Incompatible phrase or pattern catalogue.")
        tables.append(report.fixed.entries if kind == "fixed" else report.patterns.entries)
    rows = []
    for cells in zip(*tables, strict=True):
        head = cells[0]
        if any(c.key != head.key for c in cells):
            raise ValueError("Misaligned catalogue entries.")
        if include_unused or any(c.count for c in cells):
            rows.append(ComparisonRow(head.key, head.category, head.label, cells))
    return tuple(rows)


def summarise(p: ProcessedPassage, hits: tuple[Match, ...],
              rules: Iterable[PhraseRule | PatternRule]) -> MatchSummary:
    groups: dict[str, list[Match]] = defaultdict(list)
    for hit in hits:
        groups[hit.key].append(hit)
    n, size = p.word_count, len(p.sentences)
    entries = []
    empty = occurrence_table((), n)
    for rule in rules:
        matches = tuple(groups.get(rule.key, ()))
        variants = occurrence_table(((m.variant, m.span) for m in matches), n) if matches else empty
        entries.append(FamilyStatistics(rule.key, rule.category, rule.label, matches, variants, size))
    return MatchSummary(
        hits, tuple(entries),
        occurrence_table(((m.key, m.span) for m in hits), n),
        occurrence_table(((m.category, m.span) for m in hits), n),
        occurrence_table(((m.key, m.span) for m in hits if m.sentence_opening), n),
        tuple(sorted({i for m in hits for i in m.sentence_indices})), size,
    )


def calculate_phrases(p: ProcessedPassage, grammar: GrammarStatistics,
                      references: tuple[int, ...], numerical: tuple[int, ...],
                      *, words: tuple[Word, ...] | None = None) -> PhraseStatistics:
    if words is None:
        words = prepare_words(p, grammar, references, numerical)
    return PhraseStatistics(
        summarise(p, match_phrases(words), PHRASES),
        summarise(p, match_patterns(words), PATTERNS),
    )
