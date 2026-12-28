"""Immutable frequency tables with original-text spans for every occurrence."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from .measures import FrequencyUnit, percentage, relative_frequency
from .passage import TextSpan


@dataclass(frozen=True)
class OccurrenceTable:
    rows: tuple[tuple[str, tuple[TextSpan, ...]], ...]
    word_count: int
    total: int

    @property
    def counts(self) -> tuple[tuple[str, int], ...]:
        return tuple((key, len(spans)) for key, spans in self.rows)

    def spans(self, key: str) -> tuple[TextSpan, ...]:
        return next((spans for label, spans in self.rows if label == key), ())

    def count(self, key: str) -> int:
        return len(self.spans(key))

    def rate(self, key: str | None = None, unit: FrequencyUnit = "raw") -> int | float | None:
        count = self.total if key is None else self.count(key)
        return relative_frequency(count, self.word_count, unit)

    def share(self, key: str, *, denominator: int | None = None) -> float | None:
        """Percentage of table hits. Supply the population for overlapping attributes."""
        return percentage(self.count(key), self.total if denominator is None else denominator)


def occurrence_table(hits: Iterable[tuple[str, TextSpan]], word_count: int) -> OccurrenceTable:
    groups: dict[str, list[TextSpan]] = defaultdict(list)
    for key, span in hits:
        groups[key].append(span)
    keys = sorted(groups, key=lambda k: (-len(groups[k]), k.casefold(), k))
    rows = tuple((k, tuple(sorted(groups[k], key=lambda s: s.start))) for k in keys)
    return OccurrenceTable(rows, word_count, sum(len(v) for v in groups.values()))
