"""Shared read-only lookups and on-demand vocabulary evidence."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from heapq import nsmallest
from types import MappingProxyType
from typing import Literal

from .descriptive import PassageStatistics
from .measures import FrequencyUnit, relative_frequency
from .ngrams import Source
from .passage import TextSpan
from .vocabulary import VocabularyEntry, VocabularyStatistics

Group = Literal["shared", "first_only", "second_only"]


@dataclass(frozen=True, slots=True)
class VocabularyIndex:
    source: Source = field(repr=False)
    entries: Mapping[str, VocabularyEntry] = field(repr=False)

    @classmethod
    def build(cls, source: Source, vocabulary: VocabularyStatistics) -> "VocabularyIndex":
        lookup = {e.term: e for e in vocabulary.entries}
        if len(lookup) != len(vocabulary.entries):
            raise ValueError("Duplicate term in vocabulary statistics.")
        return cls(source, MappingProxyType(lookup))


@dataclass(frozen=True, slots=True)
class ComparisonInputs:
    wording: VocabularyIndex
    content: VocabularyIndex

    @classmethod
    def build(cls, passage: PassageStatistics) -> "ComparisonInputs":
        source = passage.discovery.source
        return cls(VocabularyIndex.build(source, passage.vocabulary.wording),
                   VocabularyIndex.build(source, passage.vocabulary.content))


@dataclass(frozen=True, slots=True)
class TermEvidence:
    entry: VocabularyEntry | None
    source: Source = field(repr=False)

    @property
    def count(self) -> int:
        return self.entry.frequency if self.entry is not None else 0

    @property
    def word_indices(self) -> tuple[int, ...]:
        return self.entry.word_indices if self.entry is not None else ()

    @property
    def spans(self) -> tuple[TextSpan, ...]:
        return tuple(self.source.words[i].span for i in self.word_indices)

    @property
    def original_forms(self) -> tuple[tuple[str, int], ...]:
        return self.entry.original_forms if self.entry is not None else ()

    def rate(self, unit: FrequencyUnit = "raw") -> int | float | None:
        return relative_frequency(self.count, len(self.source.words), unit)


@dataclass(frozen=True, slots=True)
class EvidenceRow:
    term: str
    first: TermEvidence
    second: TermEvidence

    def values(self, unit: FrequencyUnit = "raw") -> tuple[int | float | None, int | float | None]:
        return self.first.rate(unit), self.second.rate(unit)


def term_evidence(a: VocabularyIndex, b: VocabularyIndex, term: str) -> EvidenceRow:
    left, right = a.entries.get(term), b.entries.get(term)
    if left is None and right is None:
        raise KeyError("Term absent from both passages.")
    return EvidenceRow(term, TermEvidence(left, a.source), TermEvidence(right, b.source))


def evidence_page(a: VocabularyIndex, b: VocabularyIndex, group: Group, *,
                  offset: int, limit: int) -> tuple[EvidenceRow, ...]:
    """Rank by combined frequency, then alphabetical key, materialising only requested rows."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
        raise ValueError("Use a nonnegative offset and a positive limit.")
    if group not in ("shared", "first_only", "second_only"):
        raise ValueError("Unknown vocabulary evidence group.")
    left, right = (b.entries, a.entries) if group == "second_only" else (a.entries, b.entries)
    if group == "shared" and len(left) > len(right):
        left, right = right, left
    keys = (k for k in left if (k in right) == (group == "shared"))

    def rank(k: str) -> tuple[int, str, str]:
        frequency = left[k].frequency
        if group == "shared":
            frequency += right[k].frequency
        return -frequency, k.casefold(), k

    page = nsmallest(offset + limit, keys, key=rank)
    return tuple(term_evidence(a, b, k) for k in page[offset:])
