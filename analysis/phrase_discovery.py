"""Align automatic phrase indexes by submitted position, including duplicates."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .extended_phrases import ExtendedMatch, extended_matches
from .ngram_statistics import DiscoveryRow, NGramIndex, PassageDiscovery
from .ngrams import DiscoveryConfig, Key, View
from .phrase_filters import PhraseQuery, select_rows


def _position(i: int, size: int) -> None:
    if type(i) is not int or not 0 <= i < size:
        raise ValueError("Expected a zero-based passage index.")


@dataclass(frozen=True, slots=True)
class ComparisonIndex:
    indexes: tuple[NGramIndex, ...]
    masks: Mapping[Key, int]
    shared: int
    universal: int
    exclusive: tuple[int, ...]
    exclusive_repeated: tuple[int, ...]
    pair_counts: tuple[tuple[int, ...], ...]

    @property
    def union(self) -> int:
        return len(self.masks)

    @property
    def partial(self) -> int:
        return self.shared - self.universal

    def row(self, key: Key) -> DiscoveryRow:
        if key not in self.masks:
            raise KeyError("Unknown phrase.")
        return DiscoveryRow(key, tuple(index.cell(key) for index in self.indexes))

    def shared_count(self, i: int, j: int) -> int:
        _position(i, len(self.indexes))
        _position(j, len(self.indexes))
        if i == j:
            raise ValueError("Choose two different passages.")
        return self.pair_counts[i][j]


def _compare(indexes: tuple[NGramIndex, ...]) -> ComparisonIndex:
    # Each set bit identifies one submitted position. There are at most 63
    # nonempty combinations under the current six-passage input limit.
    masks: dict[Key, int] = {}
    for i, index in enumerate(indexes):
        bit = 1 << i
        for key in index.positions:
            masks[key] = masks.get(key, 0) | bit
    counts = Counter(masks.values())
    size = len(indexes)
    shared = sum(freq for mask, freq in counts.items() if mask.bit_count() > 1)
    universal = counts[(1 << size) - 1] if size > 1 else 0
    exclusive = tuple(counts[1 << i] for i in range(size))
    repeated = [0] * size
    for key, mask in masks.items():
        if mask.bit_count() == 1:
            i = mask.bit_length() - 1
            if len(indexes[i].positions[key]) > 1:
                repeated[i] += 1
    pairs = tuple(tuple(sum(freq for mask, freq in counts.items()
                            if mask & (1 << i) and mask & (1 << j))
                        for j in range(size)) for i in range(size))
    return ComparisonIndex(indexes, MappingProxyType(masks), shared, universal,
                           exclusive, tuple(repeated), pairs)


@dataclass(frozen=True, slots=True)
class RunDiscovery:
    passages: tuple[PassageDiscovery, ...]
    config: DiscoveryConfig
    wording: tuple[ComparisonIndex, ...]
    normalised: tuple[ComparisonIndex, ...]
    extended: tuple[ExtendedMatch, ...]

    def at(self, n: int, view: View = "wording") -> ComparisonIndex:
        index = self.config.index(n, view)
        return (self.wording if view == "wording" else self.normalised)[index]

    def rows(self, query: PhraseQuery = PhraseQuery()) -> tuple[DiscoveryRow, ...]:
        return select_rows(self, query)

    def longest_repeated(self, i: int) -> ExtendedMatch | None:
        _position(i, len(self.passages))
        return next((m for m in self.extended if (i, i) in m.pairs), None)

    def longest_shared(self, i: int, j: int) -> ExtendedMatch | None:
        _position(i, len(self.passages))
        _position(j, len(self.passages))
        if i == j:
            raise ValueError("Choose two different passages.")
        pair = min(i, j), max(i, j)
        return next((m for m in self.extended if pair in m.pairs), None)


def compare_discoveries(passages: tuple[PassageDiscovery, ...]) -> RunDiscovery:
    if not passages or any(p.config != passages[0].config for p in passages):
        raise ValueError("Supply at least one passage with consistent discovery settings.")
    config = passages[0].config

    def compare(view: View) -> tuple[ComparisonIndex, ...]:
        return tuple(_compare(tuple(p.at(n, view) for p in passages)) for n in config.lengths)

    wording = compare("wording")
    normal = wording if all(p.normalised is p.wording for p in passages) else compare("normalised")
    return RunDiscovery(passages, config, wording, normal,
                        extended_matches(tuple(p.source for p in passages)))
