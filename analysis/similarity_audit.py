"""Optional full evidence audit. Walk stored keys once per comparison without sorting."""

from collections import Counter
from collections.abc import Iterator
from itertools import chain
from math import fsum, isclose
from typing import Literal

from .descriptive import RunStatistics
from .ngram_statistics import NGramIndex, PhraseCell
from .phrase_similarity import PhraseComparison, PhraseEvidence
from .similarity import SimilarityReport
from .similarity_consistency import _require
from .similarity_evidence import EvidenceRow, VocabularyIndex
from .statistics_checks import check_stored_indexes
from .vocabulary import VocabularyStatistics
from .vocabulary_similarity import VocabularyComparison


def _terms(index: VocabularyIndex, stats: VocabularyStatistics) -> None:
    source = index.source
    links = Counter(stats.occurrence_word_indices)
    for entry in index.entries.values():
        positions = entry.word_indices
        _require(tuple(sorted(positions)) == positions and all(type(i) is int for i in positions),
                 "Invalid evidence position order.")
        links.subtract(positions)
        forms = Counter(source.words[i].span.extract(source.text) for i in positions)
        _require(len(entry.original_forms) == len(forms) and dict(entry.original_forms) == forms,
                 "Vocabulary evidence has incorrect original forms.")
    _require(not any(links.values()), "Incorrect term occurrence positions.")


def _cell(cell: PhraseCell, index: NGramIndex, key: tuple[str, ...]) -> int:
    source = index.source
    starts = index.positions.get(key, ())
    _require(cell.source is source and cell.n == index.n and cell.starts == starts
             and cell.count == len(starts), "Incorrect phrase evidence source or count.")
    forms: dict[str, None] = {}
    for start, positions, span in zip(starts, cell.word_indices, cell.spans, strict=True):
        stop = start + index.n
        _require(positions == tuple(range(start, stop))
                 and span.start == source.words[start].span.start
                 and span.end == source.words[stop - 1].span.end, "Invalid phrase highlight.")
        forms[span.extract(source.text)] = None
    _require(tuple(forms) == cell.original_forms, "Incorrect phrase original forms.")
    return len(starts)


def _rows(view: VocabularyComparison | PhraseComparison
          ) -> Iterator[tuple[EvidenceRow | PhraseEvidence, int, int]]:
    if isinstance(view, VocabularyComparison):
        a, b = view.first, view.second
        for term in chain(a.entries, (t for t in b.entries if t not in a.entries)):
            row = view.term(term)
            _require(row.term == term, "Incorrect evidence term.")
            for cell, index in ((row.first, a), (row.second, b)):
                entry = index.entries.get(term)
                positions = () if entry is None else entry.word_indices
                _require(cell.source is index.source and cell.entry is entry
                         and cell.word_indices == positions and cell.count == len(positions)
                         and cell.original_forms == (() if entry is None else entry.original_forms)
                         and cell.spans == tuple(index.source.words[i].span for i in positions),
                         "Incorrect term highlight or count.")
            yield row, row.first.count, row.second.count
    else:
        x, y = view.first.index, view.second.index
        for key in chain(x.positions, (k for k in y.positions if k not in x.positions)):
            phrase = view.phrase(key)
            _require(phrase.key == key, "Incorrect evidence phrase.")
            yield phrase, _cell(phrase.first, x, key), _cell(phrase.second, y, key)


def _same(actual: float | None, expected: float | None) -> bool:
    if expected is None:
        return actual is None
    return actual is not None and isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-14)


def _audit_pair(view: VocabularyComparison | PhraseComparison) -> None:
    if isinstance(view, VocabularyComparison):
        lengths = len(view.first.source.words), len(view.second.source.words)
        totals = tuple(sum(e.frequency for e in side.entries.values()) for side in (view.first, view.second))
    else:
        lengths = len(view.first.index.source.words), len(view.second.index.source.words)
        totals = view.first.total, view.second.total

    norm = view.first_magnitude * view.second_magnitude
    dot = view.dot_product
    left = right = products = count = shared = 0
    units: tuple[Literal["raw", 10, 25], ...] = ("raw", 10, 25)
    amounts: list[tuple[float, float, float]] = []
    for row, x, y in _rows(view):
        count += 1
        left += x
        right += y
        shared += bool(x and y)
        product = x * y
        products += product
        _require(row.product == product and row.values() == (x, y), "Incorrect frequency product.")
        for unit in units:
            if unit == "raw":
                delta = y - x
            else:
                a, b = lengths
                expected = (unit * x / a if a else None, unit * y / b if b else None)
                _require(row.values(unit) == expected, "Incorrect evidence rates.")
                delta = unit * (y * a - x * b) / (a * b) if a and b else None
            _require(_same(row.difference(unit), delta)
                     and _same(row.absolute_difference(unit), None if delta is None else abs(delta)),
                     "Incorrect frequency difference.")
        fraction, points, share = row.contribution, row.contribution_points, row.contribution_share
        _require(_same(fraction, product / norm if norm else None)
                 and _same(points, 100 * product / norm if norm else None)
                 and _same(share, 100 * product / dot if dot else None),
                 "Incorrect contribution for a frequency row.")
        amounts.append((fraction or 0.0, points or 0.0, share or 0.0))

    _require((left, right) == totals and products == dot and count == view.union_count
             and shared == view.shared_count, "Incomplete frequency evidence.")
    if norm:
        _require(_same(fsum(v[0] for v in amounts), view.cosine.value)
                 and _same(fsum(v[1] for v in amounts), view.cosine.percentage)
                 and _same(fsum(v[2] for v in amounts), 100 if dot else 0),
                 "Incorrect contribution totals.")


def audit_evidence(statistics: RunStatistics, report: SimilarityReport) -> None:
    """Run only after ordinary consistency checks. No language model or raw text logging."""
    seen: set[int] = set()
    for p, inputs in zip(statistics.passages, report.inputs, strict=True):
        if id(p) in seen:
            continue
        seen.add(id(p))
        source = p.discovery.source
        end = 0
        for word in source.words:
            _require(end <= word.span.start < word.span.end <= len(source.text),
                     "Invalid written word span.")
            end = word.span.end
        _terms(inputs.wording, p.vocabulary.wording)
        _terms(inputs.content, p.vocabulary.content)
        check_stored_indexes(p.discovery)

    checked: set[int] = set()
    for pair in report.pairs:
        _audit_pair(pair.wording)
        _audit_pair(pair.content)
        for result in chain(pair.phrases.wording, pair.phrases.normalised):
            if id(result) not in checked:
                checked.add(id(result))
                _audit_pair(result)
