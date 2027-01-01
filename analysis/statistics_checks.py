"""Independent checks on full indexes, separate from display filters and ranking."""

from collections import defaultdict
from itertools import combinations_with_replacement
from math import isclose

from .extended_phrases import MAX_EXTENDED, MIN_EXTENDED, ExtendedMatch, extended_matches
from .ngram_statistics import NGramIndex, PassageDiscovery
from .ngrams import DiscoveryConfig, Segment, Source, View, make_source
from .passage import ProcessedPassage
from .phrase_discovery import ComparisonIndex, RunDiscovery
from .phrase_matching import Word


class StatisticsConsistencyError(ValueError):
    """An internal result disagrees with its source or another measurement."""


def require(ok: bool, detail: str) -> None:
    if not ok:
        raise StatisticsConsistencyError(detail)


def _segments(source: Source) -> dict[int, Segment]:
    """Map original positions to segments and verify every cut against source gaps."""
    locations: dict[int, Segment] = {}
    for segment in source.segments:
        require(bool(segment.wording) and len(segment.wording) == len(segment.normalised),
                "Misaligned phrase views.")
        for i, form in enumerate(segment.wording, segment.start):
            require(0 <= i < len(source.words) and i not in locations
                    and source.words[i].form == form, "Invalid phrase segment.")
            locations[i] = segment
    for i, w in enumerate(source.words):
        require((i in locations) == (w.form is not None), "Invalid phrase eligibility.")
        if i and i in locations and i - 1 in locations:
            prev = source.words[i - 1]
            adjacent = (prev.sentence == w.sentence and prev.paragraph == w.paragraph
                        and prev.item == w.item and source.text[prev.span.end:w.span.start].isspace())
            require(adjacent == (locations[i - 1] is locations[i]), "Incorrect phrase boundary.")
    return locations


def _index(table: NGramIndex, source: Source, locations: dict[int, Segment],
           n: int, view: View) -> None:
    require(table.n == n and table.source is source, "Incorrect phrase index binding.")
    expected = sum(max(0, len(s.wording) - n + 1) for s in source.segments)
    seen = bytearray(len(source.words))
    repeated = additional = 0
    for key, starts in table.positions.items():
        require(len(key) == n and bool(starts), "Invalid phrase key or empty entry.")
        previous = -1
        for i in starts:
            require(type(i) is int and previous < i and i in locations and not seen[i],
                    "Invalid, duplicate or unordered phrase position.")
            segment = locations[i]
            offset = i - segment.start
            forms = segment.wording if view == "wording" else segment.normalised
            require(forms[offset:offset + n] == key, "Phrase evidence disagrees with source.")
            seen[i] = 1
            previous = i
        repeated += len(starts) > 1
        additional += len(starts) - 1
    require(sum(seen) == expected == table.total and table.distinct + additional == expected
            and table.repeated == repeated and table.additional_occurrences == additional,
            "Incomplete phrase windows or inconsistent repetition counts.")
    diversity, rate = table.diversity, table.repetition_rate
    if expected:
        require(diversity is not None and rate is not None and isclose(diversity + rate, 100),
                "Invalid phrase diversity.")
    else:
        require(diversity is None and rate is None, "Empty phrase rates must be unavailable.")


def check_indexes(p: ProcessedPassage, words: tuple[Word, ...], result: PassageDiscovery,
                  config: DiscoveryConfig) -> None:
    source = result.source
    require(result.config == config and source == make_source(p, words),
            "Incorrect discovery source or settings.")
    check_stored_indexes(result)


def check_stored_indexes(result: PassageDiscovery) -> None:
    """Validate all windows against stored word segments without rebuilding a source."""
    source = result.source
    locations = _segments(source)
    for n, wording, normalised in zip(result.config.lengths, result.wording, result.normalised, strict=True):
        _index(wording, source, locations, n, "wording")
        _index(normalised, source, locations, n, "normalised")


def _comparison(table: ComparisonIndex, indexes: tuple[NGramIndex, ...]) -> None:
    require(len(table.indexes) == len(indexes) and all(a is b for a, b in zip(table.indexes, indexes)),
            "Incorrect passage order in comparison.")
    keys = [t.positions.keys() for t in indexes]
    size = len(keys)
    # Direct set operations provide an independent check of the bit-mask algorithm.
    union = set().union(*keys)
    require(union == table.masks.keys(), "Phrase union disagrees.")
    shared = universal = 0
    exclusive = [0] * size
    repeated = [0] * size
    for key in union:
        positions = [i for i, group in enumerate(keys) if key in group]
        require(table.masks[key] == sum(1 << i for i in positions), "Incorrect phrase membership.")
        if len(positions) == 1:
            i = positions[0]
            exclusive[i] += 1
            repeated[i] += len(indexes[i].positions[key]) > 1
        else:
            shared += 1
            universal += len(positions) == size
    require((table.shared, table.universal, table.partial) == (shared, universal, shared - universal)
            and table.exclusive == tuple(exclusive) and table.exclusive_repeated == tuple(repeated)
            and table.union == shared + sum(exclusive), "Inconsistent phrase coverage.")
    require(len(table.pair_counts) == size and all(len(row) == size for row in table.pair_counts),
            "Invalid pair matrix dimensions.")
    for i, j in combinations_with_replacement(range(size), 2):
        count = len(keys[i]) if i == j else len(keys[i] & keys[j])
        require(table.pair_counts[i][j] == table.pair_counts[j][i] == count,
                "Incorrect pairwise phrase intersection.")


# Distinct integer sentinels represent segment edges. A boundary never extends a match.
Context = tuple[str | int, str | int]


def _witnesses(contexts: set[Context]) -> set[Context]:
    """Keep at most five examples to test two-sided maximality without quadratic work."""
    if not contexts:
        return set()
    first = next(iter(contexts))
    result = {first}
    # A partner incompatible with first shares its left or right neighbour.
    # On that side choose a different neighbour. Two distinct options on the
    # opposite side suffice since the partner can block only one of them.
    for side in (0, 1):
        seen = set()
        for item in contexts:
            if item[side] != first[side] and item[1 - side] not in seen:
                result.add(item)
                seen.add(item[1 - side])
                if len(seen) == 2:
                    break
    return result


def _extended(match: ExtendedMatch, sources: tuple[Source, ...],
              locations: tuple[dict[int, Segment], ...]) -> None:
    key = match.row.key
    n = len(key)
    require(MIN_EXTENDED <= n <= MAX_EXTENDED and len(match.row.cells) == len(sources),
            "Invalid extended phrase length or columns.")
    witnesses: list[set[Context]] = []
    continuations: list[dict[str, set[str | int]]] = []
    edge = 0
    for cell, source, members in zip(match.row.cells, sources, locations, strict=True):
        require(cell.source is source and cell.n == n, "Invalid extended phrase source.")
        contexts: set[Context] = set()
        following: dict[str, set[str | int]] = defaultdict(set)
        previous = -1
        for i in cell.starts:
            require(type(i) is int and previous < i and i in members, "Invalid extended position.")
            previous = i
            segment = members[i]
            forms = segment.wording
            start = i - segment.start
            end = start + n
            require(forms[start:end] == key, "Extended wording disagrees with source.")
            left = forms[start - 1] if start else edge
            right = forms[end] if end < len(forms) else edge
            edge += 1
            contexts.add((left, right))
            if n == MAX_EXTENDED and isinstance(right, str):
                following[right].add(left)
        witnesses.append(_witnesses(contexts))
        continuations.append(following)
    pairs = []
    capped = []
    for i, j in combinations_with_replacement(range(len(sources)), 2):
        a, b = continuations[i], continuations[j]
        extends = any(len(a[r] | b[r]) > 1 for r in a.keys() & b.keys())
        if extends:
            capped.append((i, j))
        if extends or any(x != u and y != v for x, y in witnesses[i] for u, v in witnesses[j]):
            pairs.append((i, j))
    require(bool(pairs) and tuple(pairs) == match.pairs and tuple(capped) == match.capped_pairs,
            "Invalid maximal pairs or truncation flags.")


def check_comparison(d: RunDiscovery, passages: tuple[PassageDiscovery, ...]) -> None:
    require(d.config == passages[0].config and len(d.passages) == len(passages)
            and all(a is b for a, b in zip(d.passages, passages)), "Invalid discovery columns.")
    for n, wording, normalised in zip(d.config.lengths, d.wording, d.normalised, strict=True):
        _comparison(wording, tuple(p.at(n) for p in passages))
        _comparison(normalised, tuple(p.at(n, "normalised") for p in passages))
    sources = tuple(p.source for p in passages)
    if d.extended:
        locations = tuple(_segments(source) for source in sources)
        for match in d.extended:
            _extended(match, sources, locations)
    # The local evidence checks cannot detect a whole missing group.
    require(d.extended == extended_matches(sources), "Missing or misordered extended matches.")
