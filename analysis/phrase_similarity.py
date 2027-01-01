"""Pairwise phrase scores over complete Phase 5 indexes, with evidence on demand."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt

from .cosine import CosineSummary, cosine_summary
from .frequency_comparison import FrequencyQuery, frequency_keys
from .measures import FrequencyUnit
from .ngram_statistics import NGramIndex, PhraseCell
from .ngrams import DiscoveryConfig, Key, View
from .phrase_discovery import RunDiscovery
from .similarity_evidence import Group, frequency_difference
from .similarity_scores import SimilarityScore
from .similarity_timing import stage


@dataclass(frozen=True, slots=True)
class PhraseEvidence:
    key: Key
    first: PhraseCell
    second: PhraseCell
    _summary: CosineSummary = field(repr=False)

    def values(self, unit: FrequencyUnit = "raw") -> tuple[int | float | None, int | float | None]:
        return self.first.rate(unit), self.second.rate(unit)

    def difference(self, unit: FrequencyUnit = 25) -> int | float | None:
        return frequency_difference(self.first.count, self.second.count,
                                    len(self.first.source.words), len(self.second.source.words), unit)

    def absolute_difference(self, unit: FrequencyUnit = 25) -> int | float | None:
        delta = self.difference(unit)
        return None if delta is None else abs(delta)

    @property
    def product(self) -> int:
        return self.first.count * self.second.count

    @property
    def contribution(self) -> float | None:
        return self._summary.contribution(self.product)

    @property
    def contribution_points(self) -> float | None:
        return self._summary.points(self.product)

    @property
    def contribution_share(self) -> float | None:
        return self._summary.share(self.product)


@dataclass(frozen=True, slots=True)
class PhraseVector:
    index: NGramIndex = field(repr=False)
    total: int
    squared_magnitude: int
    magnitude: float

    @classmethod
    def build(cls, index: NGramIndex) -> PhraseVector:
        total = squared = 0
        for starts in index.positions.values():
            count = len(starts)
            total += count
            squared += count * count
        return cls(index, total, squared, sqrt(squared))


@dataclass(frozen=True, slots=True)
class PhraseComparison:
    first: PhraseVector
    second: PhraseVector
    shared_count: int
    jaccard: SimilarityScore
    first_coverage: SimilarityScore
    second_coverage: SimilarityScore
    frequency_summary: CosineSummary

    @property
    def n(self) -> int:
        return self.first.index.n

    @property
    def first_count(self) -> int:
        return self.first.index.distinct

    @property
    def second_count(self) -> int:
        return self.second.index.distinct

    @property
    def union_count(self) -> int:
        return self.first_count + self.second_count - self.shared_count

    @property
    def first_only_count(self) -> int:
        return self.first_count - self.shared_count

    @property
    def second_only_count(self) -> int:
        return self.second_count - self.shared_count

    @property
    def cosine(self) -> SimilarityScore:
        return self.frequency_summary.score

    @property
    def dot_product(self) -> int:
        return self.frequency_summary.dot_product

    @property
    def first_magnitude(self) -> float:
        return self.first.magnitude

    @property
    def second_magnitude(self) -> float:
        return self.second.magnitude

    def reversed(self) -> PhraseComparison:
        return PhraseComparison(self.second, self.first, self.shared_count, self.jaccard.reversed(),
                                self.second_coverage.reversed(), self.first_coverage.reversed(),
                                self.frequency_summary.reversed())

    def phrase(self, key: Key) -> PhraseEvidence:
        if not isinstance(key, tuple) or len(key) != self.n or not all(isinstance(k, str) for k in key):
            raise ValueError("Supply one tuple of phrase keys of the selected length.")
        a, b = self.first.index, self.second.index
        if key not in a.positions and key not in b.positions:
            raise KeyError("Phrase absent from both passages.")
        return PhraseEvidence(key, a.cell(key), b.cell(key), self.frequency_summary)

    def frequencies(self, query: FrequencyQuery = FrequencyQuery()) -> tuple[PhraseEvidence, ...]:
        a, b = self.first.index, self.second.index
        keys = frequency_keys(a.positions, b.positions, len(a.source.words), len(b.source.words),
                              len, self.frequency_summary, query)
        return tuple(self.phrase(key) for key in keys)

    def evidence(self, group: Group = "shared", *, offset: int = 0,
                 limit: int = 25) -> tuple[PhraseEvidence, ...]:
        if group not in ("shared", "first_only", "second_only"):
            raise ValueError("Unknown phrase evidence group.")
        return self.frequencies(FrequencyQuery(group=group, sort="combined", offset=offset, limit=limit))


def _compare(a: PhraseVector, b: PhraseVector, shared: int) -> PhraseComparison:
    x, y = a.index.distinct, b.index.distinct
    if not x or not y:
        if not x and not y:
            missing = SimilarityScore(None, "no_ngrams_both")
        elif not x:
            missing = SimilarityScore(None, "no_ngrams_first")
        else:
            missing = SimilarityScore(None, "no_ngrams_second")
        return PhraseComparison(a, b, 0, missing, missing, missing, CosineSummary(0, missing))

    dot = 0
    if a is b:
        dot = a.squared_magnitude
    elif shared:
        small, large = a.index.positions, b.index.positions
        if x > y:
            small, large = large, small
        dot = sum(len(starts) * len(large.get(key, ())) for key, starts in small.items())
    return PhraseComparison(a, b, shared, SimilarityScore(shared / (x + y - shared)),
                            SimilarityScore(shared / x), SimilarityScore(shared / y),
                            cosine_summary(dot, a, b))


@dataclass(frozen=True, slots=True)
class PairPhrases:
    config: DiscoveryConfig
    wording: tuple[PhraseComparison, ...]
    normalised: tuple[PhraseComparison, ...]

    def at(self, n: int, view: View = "wording") -> PhraseComparison:
        k = self.config.index(n, view)
        return (self.wording if view == "wording" else self.normalised)[k]

    def reversed(self) -> PairPhrases:
        wording = tuple(item.reversed() for item in self.wording)
        normalised = tuple(back if w is norm else norm.reversed()
                           for w, norm, back in zip(self.wording, self.normalised, wording, strict=True))
        return PairPhrases(self.config, wording, normalised)


class PhraseScorer:
    """Caches live for one run. Shared indexes stay alive through the discovery report."""

    def __init__(self, discovery: RunDiscovery):
        self.discovery = discovery
        self._vectors: dict[int, PhraseVector] = {}
        self._comparisons: dict[tuple[int, int], PhraseComparison] = {}

    def _vector(self, index: NGramIndex) -> PhraseVector:
        key = id(index)
        if key not in self._vectors:
            with stage("PhraseVec"):
                self._vectors[key] = PhraseVector.build(index)
        return self._vectors[key]

    def _score(self, i: int, j: int, n: int, view: View) -> PhraseComparison:
        table = self.discovery.at(n, view)
        a, b = table.indexes[i], table.indexes[j]
        key = id(a), id(b)
        if key not in self._comparisons:
            reverse = self._comparisons.get((id(b), id(a)))
            self._comparisons[key] = (reverse.reversed() if reverse is not None else
                                      _compare(self._vector(a), self._vector(b), table.shared_count(i, j)))
        return self._comparisons[key]

    def pair(self, i: int, j: int) -> PairPhrases:
        config = self.discovery.config
        return PairPhrases(config, tuple(self._score(i, j, n, "wording") for n in config.lengths),
                           tuple(self._score(i, j, n, "normalised") for n in config.lengths))
