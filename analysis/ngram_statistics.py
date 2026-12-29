"""Complete per-passage indexes. Expand source evidence only when requested."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .measures import FrequencyUnit, percentage, relative_frequency
from .ngrams import DiscoveryConfig, Key, Source, View, make_source
from .passage import ProcessedPassage, TextSpan
from .phrase_matching import Word


@dataclass(frozen=True, slots=True)
class PhraseCell:
    source: Source = field(repr=False)
    n: int
    starts: tuple[int, ...]

    @property
    def count(self) -> int:
        return len(self.starts)

    def rate(self, unit: FrequencyUnit = "raw") -> int | float | None:
        return relative_frequency(self.count, len(self.source.words), unit)

    @property
    def spans(self) -> tuple[TextSpan, ...]:
        return tuple(self.source.span(i, self.n) for i in self.starts)

    @property
    def word_indices(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(range(i, i + self.n)) for i in self.starts)

    @property
    def original_forms(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(span.extract(self.source.text) for span in self.spans))

    @property
    def content_counts(self) -> tuple[int, ...]:
        return tuple(sum(self.source.content[i:i + self.n]) for i in self.starts)

    @property
    def openings(self) -> int:
        return sum(self.source.words[i].initial for i in self.starts)

    @property
    def sentence_indices(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(self.source.words[i].sentence for i in self.starts))

    @property
    def sentence_coverage(self) -> float | None:
        return percentage(len(self.sentence_indices), self.source.sentence_count)


@dataclass(frozen=True, slots=True)
class NGramIndex:
    source: Source = field(repr=False)
    n: int
    positions: Mapping[Key, tuple[int, ...]]

    def cell(self, key: Key) -> PhraseCell:
        if len(key) != self.n:
            raise ValueError("Key length does not match index.")
        return PhraseCell(self.source, self.n, self.positions.get(key, ()))

    @property
    def total(self) -> int:
        return sum(map(len, self.positions.values()))

    @property
    def distinct(self) -> int:
        return len(self.positions)

    @property
    def repeated(self) -> int:
        return sum(len(v) > 1 for v in self.positions.values())

    @property
    def additional_occurrences(self) -> int:
        return self.total - self.distinct

    @property
    def diversity(self) -> float | None:
        return percentage(self.distinct, self.total)

    @property
    def repetition_rate(self) -> float | None:
        total = self.total
        return percentage(total - self.distinct, total)

    @property
    def highest_frequency(self) -> int:
        return max(map(len, self.positions.values()), default=0)

    @property
    def most_frequent(self) -> tuple[Key, ...]:
        high = self.highest_frequency
        return tuple(sorted(k for k, v in self.positions.items() if len(v) == high))


@dataclass(frozen=True, slots=True)
class PassageDiscovery:
    source: Source = field(repr=False)
    config: DiscoveryConfig
    wording: tuple[NGramIndex, ...]
    normalised: tuple[NGramIndex, ...]

    def at(self, n: int, view: View = "wording") -> NGramIndex:
        index = self.config.index(n, view)
        return (self.wording if view == "wording" else self.normalised)[index]


def _index(source: Source, n: int, view: View) -> NGramIndex:
    starts: dict[Key, list[int]] = defaultdict(list)
    for key, position in source.windows(n, view):
        starts[key].append(position)
    return NGramIndex(source, n, MappingProxyType({k: tuple(v) for k, v in starts.items()}))


def discover_passage(p: ProcessedPassage, words: tuple[Word, ...],
                     config: DiscoveryConfig = DiscoveryConfig()) -> PassageDiscovery:
    source = make_source(p, words)
    wording = tuple(_index(source, n, "wording") for n in config.lengths)
    normalised = wording
    if any(s.wording is not s.normalised for s in source.segments):
        normalised = tuple(_index(source, n, "normalised") for n in config.lengths)
    return PassageDiscovery(source, config, wording, normalised)


@dataclass(frozen=True, slots=True)
class DiscoveryRow:
    key: Key
    cells: tuple[PhraseCell, ...]

    def values(self, unit: FrequencyUnit = "raw") -> tuple[int | float | None, ...]:
        return tuple(cell.rate(unit) for cell in self.cells)

    @property
    def original_forms(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(form for cell in self.cells for form in cell.original_forms))

    @property
    def passage_indices(self) -> tuple[int, ...]:
        return tuple(i for i, cell in enumerate(self.cells) if cell.starts)

    @property
    def counts(self) -> tuple[int, ...]:
        return tuple(c.count for c in self.cells)

    @property
    def total(self) -> int:
        return sum(self.counts)

    @property
    def passage_count(self) -> int:
        return sum(bool(c.starts) for c in self.cells)

    @property
    def distinct_sources(self) -> int:
        return len({c.source.text for c in self.cells if c.starts})

    @property
    def coverage(self) -> float | None:
        return percentage(self.passage_count, len(self.cells))

    @property
    def repeated(self) -> bool:
        return any(c.count >= 2 for c in self.cells)

    @property
    def shared(self) -> bool:
        return self.passage_count >= 2

    @property
    def universal(self) -> bool:
        return self.shared and self.passage_count == len(self.cells)

    @property
    def partial(self) -> bool:
        return self.shared and not self.universal

    @property
    def exclusive(self) -> bool:
        return self.passage_count == 1

    @property
    def exclusive_repeated(self) -> bool:
        return self.exclusive and self.repeated

    @property
    def singleton(self) -> bool:
        return self.total == 1
