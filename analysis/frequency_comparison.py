"""Filter and rank the full term or phrase union without changing a pair's scores."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from heapq import nsmallest
from math import isclose, isfinite
from typing import TypeVar

from .cosine import CosineSummary
from .measures import FrequencyUnit
from .similarity_evidence import EvidenceRow, VocabularyIndex, frequency_difference, term_evidence


@dataclass(frozen=True, slots=True)
class FrequencyQuery:
    group: str = "all"
    direction: str = "any"
    unit: FrequencyUnit = 25
    min_combined: int = 1
    min_difference: float | None = None
    min_contribution: float | None = None
    sort: str = "absolute"
    offset: int = 0
    limit: int = 25

    def __post_init__(self) -> None:
        if self.group not in ("all", "shared", "first_only", "second_only"):
            raise ValueError("Unknown frequency group.")
        if self.direction not in ("any", "first", "second", "equal"):
            raise ValueError("Unknown frequency direction.")
        if self.unit != "raw" and (type(self.unit) is not int or self.unit not in (10, 25)):
            raise ValueError("Choose 'raw', 10 or 25.")
        if self.sort not in ("combined", "first", "second", "difference_asc", "difference_desc",
                             "absolute", "smallest", "contribution", "alphabetical"):
            raise ValueError("Unknown frequency order.")
        if (type(self.offset) is not int or self.offset < 0 or type(self.limit) is not int
                or self.limit < 1 or type(self.min_combined) is not int or self.min_combined < 1):
            raise ValueError("Invalid count threshold or page bounds.")
        for threshold in (self.min_difference, self.min_contribution):
            if threshold is not None and (type(threshold) not in (int, float)
                                          or threshold < 0
                                          or (type(threshold) is float and not isfinite(threshold))):
                raise ValueError("Thresholds must be finite nonnegative numbers.")
        if self.min_contribution is not None and self.min_contribution > 100:
            raise ValueError("Contribution threshold must be in percentage points from 0 to 100.")


_K = TypeVar("_K", str, tuple[str, ...])
_V = TypeVar("_V")


def _keys(a: Mapping[_K, _V], b: Mapping[_K, _V], group: str) -> Iterator[_K]:
    if group in ("shared", "all"):
        left, right = a, b
        if group == "shared" and len(left) > len(right):
            left, right = right, left
        for key in left:
            if group == "all" or key in right:
                yield key
    if group == "first_only":
        yield from (key for key in a if key not in b)
    if group in ("second_only", "all"):
        yield from (key for key in b if key not in a)


def _meets(value: float | None, minimum: float | None) -> bool:
    return minimum is None or (value is not None and
                               (value >= minimum or isclose(value, minimum, rel_tol=1e-12)))


def _order(sort: str, x: int, y: int, delta: float | None,
           available: bool) -> float | None:
    # Within one column, dividing every count by the same word count preserves order.
    if sort == "combined":
        return -(x + y)
    if sort == "first":
        return -x
    if sort == "second":
        return -y
    if sort == "alphabetical":
        return 0
    if sort == "contribution":
        return -(x * y) if available else None
    if delta is None:
        return None
    if sort == "difference_asc":
        return delta
    if sort == "difference_desc":
        return -delta
    return abs(delta) if sort == "smallest" else -abs(delta)


def frequency_keys(a: Mapping[_K, _V], b: Mapping[_K, _V], size_a: int, size_b: int,
                   count: Callable[[_V], int], summary: CosineSummary,
                   query: FrequencyQuery) -> tuple[_K, ...]:
    """Select only the requested keys before building either kind of evidence."""
    def candidates() -> Iterator[tuple[bool, float, tuple[str, ...], _K]]:
        for key in _keys(a, b, query.group):
            left, right = a.get(key), b.get(key)
            x = count(left) if left is not None else 0
            y = count(right) if right is not None else 0
            if x + y < query.min_combined:
                continue
            delta = frequency_difference(x, y, size_a, size_b, query.unit)
            if query.direction != "any":
                if delta is None:
                    continue
                direction = "first" if delta < 0 else "second" if delta > 0 else "equal"
                if query.direction != direction:
                    continue
            if not _meets(None if delta is None else abs(delta), query.min_difference):
                continue
            if query.min_contribution is not None and not _meets(
                    summary.points(x * y), query.min_contribution):
                continue
            rank = _order(query.sort, x, y, delta, summary.score.available)
            folded = (key.casefold(),) if isinstance(key, str) else tuple(k.casefold() for k in key)
            yield rank is None, rank or 0, folded, key

    page = nsmallest(query.offset + query.limit, candidates())
    return tuple(key for _, _, _, key in page[query.offset:])


def frequency_page(a: VocabularyIndex, b: VocabularyIndex, summary: CosineSummary,
                   query: FrequencyQuery) -> tuple[EvidenceRow, ...]:
    keys = frequency_keys(a.entries, b.entries, len(a.source.words), len(b.source.words),
                          lambda entry: entry.frequency, summary, query)
    return tuple(term_evidence(a, b, key, summary=summary) for key in keys)
