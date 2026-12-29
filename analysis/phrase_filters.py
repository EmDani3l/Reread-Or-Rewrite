"""Display queries over complete indexes. No model calls or source edits."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from heapq import nsmallest
from typing import TYPE_CHECKING

from .ngram_statistics import DiscoveryRow, PhraseCell
from .ngrams import View

if TYPE_CHECKING:
    from .phrase_discovery import RunDiscovery


@dataclass(frozen=True, slots=True)
class PhraseQuery:
    kind: str = "shared"
    view: View = "wording"
    n: int | None = None
    passage: int | None = None
    min_count: int = 1
    min_total: int = 1
    min_passages: int = 1
    min_content: int = 0
    content_edges: bool = False
    condensed: bool = False
    sort: str = "default"
    offset: int = 0
    limit: int = 25

    def __post_init__(self) -> None:
        if self.kind not in ("all", "shared", "universal", "partial", "exclusive",
                             "exclusive_repeated", "singleton", "repeated"):
            raise ValueError("Unknown phrase filter.")
        if self.view not in ("wording", "normalised"):
            raise ValueError("Unknown phrase view.")
        if self.sort not in ("default", "frequency", "combined", "coverage",
                             "longest", "relative", "alphabetical"):
            raise ValueError("Unknown phrase order.")
        if self.n is not None and (type(self.n) is not int or not 2 <= self.n <= 10):
            raise ValueError("Unsupported phrase length.")
        if self.passage is not None and (type(self.passage) is not int or self.passage < 0):
            raise ValueError("Expected a zero-based passage index.")
        if any(type(x) is not int or x < 1 for x in
               (self.min_count, self.min_total, self.min_passages, self.limit)):
            raise ValueError("Thresholds and page size must be positive integers.")
        if (type(self.offset) is not int or self.offset < 0 or type(self.min_content) is not int
                or not 0 <= self.min_content <= 10 or type(self.content_edges) is not bool
                or type(self.condensed) is not bool):
            raise ValueError("Invalid display options.")


def _content(c: PhraseCell, query: PhraseQuery) -> bool:
    if not query.min_content and not query.content_edges:
        return True
    flags = c.source.content
    return any((not query.content_edges or (flags[i] and flags[i + c.n - 1]))
               and sum(flags[i:i + c.n]) >= query.min_content for i in c.starts)


def _selected(row: DiscoveryRow, q: PhraseQuery) -> bool:
    if q.kind != "all" and not getattr(row, q.kind):
        return False
    if row.total < q.min_total:
        return False
    local = max(q.min_count, 2 if q.kind == "repeated" else 1)
    cells = row.cells if q.passage is None else (row.cells[q.passage],)
    return any(c.count >= local and _content(c, q) for c in cells)


def _candidates(run: RunDiscovery, q: PhraseQuery) -> Iterator[DiscoveryRow]:
    size = len(run.passages)
    if q.passage is not None and q.passage >= size:
        raise ValueError("Passage index outside the run.")
    lengths = (q.n,) if q.n is not None else reversed(run.config.lengths)
    minimum = max(q.min_passages, 2 if q.kind in ("shared", "partial", "universal") else 1)
    # For each possible subphrase start, store the furthest covered word end.
    covered = [[0] * len(p.source.words) for p in run.passages] if q.condensed else []
    for n in lengths:
        index = run.at(n, q.view)
        for key, mask in index.masks.items():
            if mask.bit_count() < minimum or (q.passage is not None and not mask & (1 << q.passage)):
                continue
            row = index.row(key)
            if not _selected(row, q):
                continue
            if q.condensed:
                if all(covered[j][i] >= i + n for j, c in enumerate(row.cells) for i in c.starts):
                    continue
                # Two different keys of equal length cannot cover the same start.
                if row.total >= 2:
                    for j, c in enumerate(row.cells):
                        for i in c.starts:
                            for start in range(i, i + n - 1):
                                covered[j][start] = max(covered[j][start], i + n)
            yield row


def _order(row: DiscoveryRow, q: PhraseQuery) -> tuple:
    cells = row.cells if q.passage is None else (row.cells[q.passage],)
    n = len(row.key)
    order = q.sort
    if order == "default":
        order = "frequency" if q.kind in ("repeated", "exclusive_repeated") else "coverage"
    if order == "frequency":
        return -max(c.count for c in cells), -n, row.key
    if order == "relative":
        return -max(c.rate(25) or 0 for c in cells), -n, row.key
    if order == "combined":
        return -row.total, -n, row.key
    if order == "longest":
        return -n, -row.passage_count, -row.total, row.key
    if order == "alphabetical":
        return (row.key,)
    return -row.passage_count, -n, -row.total, row.key


def select_rows(run: RunDiscovery, query: PhraseQuery) -> tuple[DiscoveryRow, ...]:
    page = nsmallest(query.offset + query.limit, _candidates(run, query),
                     key=lambda row: _order(row, query))
    return tuple(page[query.offset:])
