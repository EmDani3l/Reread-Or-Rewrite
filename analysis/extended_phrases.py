"""Bounded, pair-specific maximal wording matches without a Cartesian join."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations_with_replacement

from .ngram_statistics import DiscoveryRow, PhraseCell
from .ngrams import Key, Source

MIN_EXTENDED = 6
MAX_EXTENDED = 50
Pair = tuple[int, int]
# Segment edges have unique integer identities. Real neighbours are strings.
Context = str | int


@dataclass(frozen=True, slots=True)
class ExtendedMatch:
    row: DiscoveryRow
    pairs: tuple[Pair, ...]
    capped_pairs: tuple[Pair, ...]

    @property
    def capped(self) -> bool:
        return bool(self.capped_pairs)


@dataclass(frozen=True, slots=True)
class _Start:
    passage: int
    start: int
    segment: Key
    offset: int
    edge: int
    left: Context


class _Contexts:
    """Count partner choices by neighbour, including the joint distribution."""

    def __init__(self, neighbours: set[tuple[Context, Context]]) -> None:
        # Repeated identical contexts cannot witness an additional maximal pair.
        self.both = neighbours
        self.left = Counter(left for left, _ in neighbours)
        self.right = Counter(right for _, right in neighbours)

    def matches(self, other: "_Contexts", at_limit: bool) -> tuple[bool, bool]:
        # A maximal pair differs on both sides. The same start always excludes
        # itself, even at a boundary. At the cap allow a matching right neighbour.
        found = False
        for left, right in self.both:
            different_left = len(other.both) - other.left[left]
            extendable = other.right[right] - int((left, right) in other.both)
            if at_limit and extendable:
                return True, True
            if different_left > extendable:
                if not at_limit:
                    return True, False
                found = True
        return found, False


def _match(sources: tuple[Source, ...], group: list[_Start], n: int,
           neighbours: dict[int, set[tuple[Context, Context]]]) -> ExtendedMatch | None:
    contexts = {i: _Contexts(values) for i, values in neighbours.items()}
    pairs = []
    capped = []
    for i, j in combinations_with_replacement(sorted(contexts), 2):
        a, b = contexts[i], contexts[j]
        if len(a.both) > len(b.both):
            a, b = b, a
        valid, truncated = a.matches(b, n == MAX_EXTENDED)
        if valid:
            pairs.append((i, j))
        if truncated:
            capped.append((i, j))
    if not pairs:
        return None
    first = group[0]
    key = first.segment[first.offset:first.offset + n]
    starts: list[list[int]] = [[] for _ in sources]
    for s in group:
        starts[s.passage].append(s.start)
    cells = tuple(PhraseCell(src, n, tuple(starts[i]))
                  for i, src in enumerate(sources))
    return ExtendedMatch(DiscoveryRow(key, cells), tuple(pairs), tuple(capped))


def extended_matches(sources: tuple[Source, ...]) -> tuple[ExtendedMatch, ...]:
    """Partition a prefix group only while it still has possible left-maximal pairs."""
    seeds: dict[Key, list[_Start]] = defaultdict(list)
    edge = 0
    for i, source in enumerate(sources):
        for segment in source.segments:
            keys = segment.wording
            for j in range(len(keys) - MIN_EXTENDED + 1):
                seeds[keys[j:j + MIN_EXTENDED]].append(
                    _Start(i, segment.start + j, keys, j, edge, keys[j - 1] if j else edge))
                edge += 1
    pending = [(MIN_EXTENDED, g) for g in seeds.values() if len(g) > 1]
    seeds.clear()
    result = []
    while pending:
        n, group = pending.pop()
        left = group[0].left
        if all(s.left == left for s in group):
            continue
        neighbours: dict[int, set[tuple[Context, Context]]] = defaultdict(set)
        children: dict[str, list[_Start]] = defaultdict(list)
        for s in group:
            end = s.offset + n
            if end < len(s.segment):
                right = s.segment[end]
                if n < MAX_EXTENDED:
                    children[right].append(s)
                neighbours[s.passage].add((s.left, right))
            else:
                neighbours[s.passage].add((s.left, s.edge))
        pending.extend((n + 1, g) for g in children.values() if len(g) > 1)
        if len(children) == 1 and len(next(iter(children.values()))) == len(group):
            continue
        match = _match(sources, group, n, neighbours)
        if match is not None:
            result.append(match)
    return tuple(sorted(result, key=lambda m: (-len(m.row.key), m.row.key)))
