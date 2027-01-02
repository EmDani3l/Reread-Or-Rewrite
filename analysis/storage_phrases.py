"""Compact phrase postings and run-wide evidence. No discovery or scoring on load."""

from collections import Counter
from itertools import combinations_with_replacement
from types import MappingProxyType

from .extended_phrases import ExtendedMatch
from .ngram_statistics import DiscoveryRow, NGramIndex, PassageDiscovery, PhraseCell
from .ngrams import DiscoveryConfig, Key, Source
from .phrase_discovery import ComparisonIndex, RunDiscovery
from .statistics_version import StatisticsMetadata
from .storage_json import array, integer, record, require


def pack_indexes(p: PassageDiscovery) -> dict:
    def postings(indexes):
        return [[list(starts) for starts in index.positions.values()] for index in indexes]

    return {"wording": postings(p.wording),
            "normalised": None if p.normalised is p.wording else postings(p.normalised)}


def _locations(source: Source):
    """Map a word position to its stored segment and offset in constant time."""
    locations = {}
    cursor = 0
    for segment in source.segments:
        keys = segment.wording
        require(cursor <= segment.start and len(keys) == len(segment.normalised) > 0)
        cursor = segment.start + len(keys)
        require(cursor <= len(source.words))
        for offset, key in enumerate(keys):
            i = segment.start + offset
            require(bool(key) and bool(segment.normalised[offset]) and source.words[i].form == key)
            locations[i] = (segment, offset)
    require(len(locations) == sum(w.form is not None for w in source.words))
    return locations


def _key(locations, start: int, n: int, normal: bool = False) -> Key:
    segment, offset = locations[start]
    keys = segment.normalised if normal else segment.wording
    require(offset + n <= len(keys))
    return keys[offset:offset+n]


def read_indexes(data: dict, source: Source, config: DiscoveryConfig) -> PassageDiscovery:
    record(data, "wording normalised")
    locations = _locations(source)

    def indexes(rows, normal):
        array(rows, len(config.lengths))
        result = []
        for n, groups in zip(config.lengths, rows, strict=True):
            positions = {}
            used: set[int] = set()
            first = -1
            for row in array(groups):
                starts = tuple(integer(v, 0, len(source.words)-n) for v in array(row))
                require(bool(starts) and starts[0] > first)
                first = starts[0]
                key = _key(locations, first, n, normal)
                require(key not in positions)
                prev = -1
                for i in starts:
                    require(i > prev and i not in used and _key(locations, i, n, normal) == key)
                    used.add(i)
                    prev = i
                positions[key] = starts
            require(len(used) == sum(max(0, len(s.wording)-n+1) for s in source.segments))
            result.append(NGramIndex(source, n, MappingProxyType(positions)))
        return tuple(result)

    wording = indexes(data["wording"], False)
    if data["normalised"] is None:
        require(all(s.wording == s.normalised for s in source.segments))
        normal = wording
    else:
        normal = indexes(data["normalised"], True)
    return PassageDiscovery(source, config, wording, normal)


def pack_discovery(run: RunDiscovery) -> dict:
    def totals(index: ComparisonIndex):
        return {"shared": index.shared, "universal": index.universal,
                "exclusive": list(index.exclusive), "exclusive_repeated": list(index.exclusive_repeated),
                "pair_counts": [list(row) for row in index.pair_counts]}

    return {"wording": [totals(i) for i in run.wording],
            "normalised": None if run.normalised is run.wording else [totals(i) for i in run.normalised],
            "extended": [{"key": list(m.row.key), "starts": [list(c.starts) for c in m.row.cells],
                          "pairs": [list(pair) for pair in m.pairs],
                          "capped_pairs": [list(pair) for pair in m.capped_pairs]} for m in run.extended]}


def _table(data: dict, indexes: tuple[NGramIndex, ...]) -> ComparisonIndex:
    record(data, "shared universal exclusive exclusive_repeated pair_counts")
    size = len(indexes)
    masks: dict[Key, int] = {}
    for i, index in enumerate(indexes):
        for key in index.positions:
            masks[key] = masks.get(key, 0) | (1 << i)
    counts = Counter(masks.values())

    def row(items):
        return tuple(integer(v) for v in array(items, size))

    result = ComparisonIndex(indexes, MappingProxyType(masks), integer(data["shared"]),
                             integer(data["universal"]), row(data["exclusive"]),
                             row(data["exclusive_repeated"]),
                             tuple(row(v) for v in array(data["pair_counts"], size)))
    require(result.universal == counts[(1 << size)-1])
    require(result.shared == len(masks) - sum(result.exclusive))
    for i, index in enumerate(indexes):
        require(result.exclusive[i] == counts[1 << i])
        require(result.exclusive_repeated[i] == sum(masks[k] == 1 << i and len(v) > 1
                                                    for k, v in index.positions.items()))
        for j in range(size):
            both = (1 << i) | (1 << j)
            require(result.pair_counts[i][j] == sum(c for m, c in counts.items() if m & both == both))
    return result


def _extended(rows, passages, meta):
    size = len(passages)
    locations = [_locations(p.source) for p in passages] if rows else []
    permitted = set(combinations_with_replacement(range(size), 2))
    seen = set()

    def pairs(items):
        values = tuple(tuple(integer(i) for i in array(v, 2)) for v in array(items))
        require(set(values) <= permitted and values == tuple(sorted(set(values))))
        return values

    for entry in array(rows):
        record(entry, "key starts pairs capped_pairs")
        key = tuple(array(entry["key"]))
        n = len(key)
        require(meta.min_extended <= n <= meta.max_extended and all(type(v) is str for v in key))
        require(key not in seen)
        seen.add(key)
        cells = []
        for i, values in enumerate(array(entry["starts"], size)):
            starts = tuple(integer(x) for x in array(values))
            require(starts == tuple(sorted(set(starts))))
            require(all(_key(locations[i], start, n) == key for start in starts))
            cells.append(PhraseCell(passages[i].source, n, starts))
        matches = pairs(entry["pairs"])
        capped = pairs(entry["capped_pairs"])
        require(bool(matches) and set(capped) <= set(matches) and (not capped or n == meta.max_extended))
        require(all(cells[i].count and cells[j].count and (i != j or cells[i].count >= 2)
                    for i, j in matches))
        yield ExtendedMatch(DiscoveryRow(key, tuple(cells)), matches, capped)


def read_discovery(data: dict, passages: tuple[PassageDiscovery, ...],
                   meta: StatisticsMetadata) -> RunDiscovery:
    record(data, "wording normalised extended")
    config = meta.discovery

    def tables(rows, view):
        return tuple(_table(row, tuple(p.at(n, view) for p in passages))
                     for n, row in zip(config.lengths, array(rows, len(config.lengths)), strict=True))

    wording = tables(data["wording"], "wording")
    if data["normalised"] is None:
        require(all(p.wording is p.normalised for p in passages))
        normal = wording
    else:
        normal = tables(data["normalised"], "normalised")
    return RunDiscovery(passages, config, wording, normal, tuple(_extended(data["extended"], passages, meta)))
