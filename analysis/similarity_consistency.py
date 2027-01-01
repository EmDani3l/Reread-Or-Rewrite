"""Verify a similarity report using the original ranked vocabulary entries."""

from math import isclose

from .descriptive import RunStatistics
from .similarity import SimilarityReport
from .similarity_evidence import ComparisonInputs, VocabularyIndex
from .similarity_matrix import METRICS
from .similarity_scores import SimilarityScore
from .similarity_version import SimilarityMetadata
from .validation import DEFAULT_LIMITS
from .vocabulary import VocabularyStatistics
from .vocabulary_similarity import VocabularyComparison


class SimilarityConsistencyError(ValueError):
    """A comparison disagrees with the supplied statistics."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SimilarityConsistencyError(message)


def _index(index: VocabularyIndex, original: VocabularyStatistics) -> None:
    _require(len(index.entries) == len(original.entries), "Vocabulary size disagrees.")
    for entry in original.entries:
        _require(index.entries.get(entry.term) is entry and entry.frequency > 0
                 and entry.written_word_count == len(index.source.words)
                 and all(0 <= i < entry.written_word_count for i in entry.word_indices),
                 "Invalid term frequency or source evidence.")


def _scores(view: VocabularyComparison, a: VocabularyIndex, b: VocabularyIndex) -> None:
    _require(view.first is a and view.second is b, "Incorrect comparison orientation.")
    left, right = set(a.entries), set(b.entries)
    shared = sum(key in right for key in left)
    union = len(left | right)
    _require(type(view.shared_count) is int and view.shared_count == shared
             and view.union_count == union and view.first_only_count == len(left - right)
             and view.second_only_count == len(right - left), "Invalid vocabulary counts.")
    scores = (view.jaccard, view.first_coverage, view.second_coverage)
    if not left or not right:
        reason = ("no_vocabulary_both" if not left and not right
                  else "no_vocabulary_second" if left else "no_vocabulary_first")
        _require(all(s.value is None and s.reason == reason for s in scores),
                 "Incorrect unavailable score or reason.")
        return
    for score, denominator in zip(scores, (union, len(left), len(right)), strict=True):
        _require(score.reason is None and score.value is not None and 0 <= score.value <= 1
                 and isclose(score.value * denominator, shared, rel_tol=1e-12),
                 "Score disagrees with the vocabulary sets.")


def _check(statistics: RunStatistics, report: SimilarityReport) -> None:
    n = statistics.passage_count
    _require(2 <= n <= DEFAULT_LIMITS.max_passages and report.passage_count == n
             and report.metadata == SimilarityMetadata(statistics.metadata),
             "Report size or metadata disagrees.")
    seen: dict[int, ComparisonInputs] = {}
    for p, inputs in zip(statistics.passages, report.inputs, strict=True):
        if id(p) in seen:
            _require(inputs is seen[id(p)], "Duplicate result was reindexed.")
            continue
        seen[id(p)] = inputs
        _require(inputs.wording.source is p.discovery.source
                 and inputs.content.source is p.discovery.source, "Vocabulary source mismatch.")
        _index(inputs.wording, p.vocabulary.wording)
        _index(inputs.content, p.vocabulary.content)

    expected = [(i, j) for i in range(n) for j in range(i + 1, n)]
    _require([(p.positions.first, p.positions.second) for p in report.pairs] == expected,
             "Missing, duplicated or unordered pairs.")
    for (i, j), pair in zip(expected, report.pairs, strict=True):
        a, b = report.inputs[i], report.inputs[j]
        _scores(pair.wording, a.wording, b.wording)
        _scores(pair.content, a.content, b.content)

    for metric in METRICS:
        matrix = report.matrix(metric)
        wording = metric.startswith("wording_")
        _require(matrix.metric == metric and len(matrix.scores) == n
                 and all(len(row) == n for row in matrix.scores), "Invalid matrix dimensions.")
        for i, inputs in enumerate(report.inputs):
            index = inputs.wording if wording else inputs.content
            diagonal = (SimilarityScore(1.0) if index.entries
                        else SimilarityScore(None, "no_vocabulary_both"))
            _require(matrix.cell(i, i) == diagonal, "Incorrect matrix diagonal.")
            for j in range(n):
                if i == j:
                    continue
                item = report.pair(i, j)
                view = item.wording if wording else item.content
                target = view.jaccard if metric.endswith("_jaccard") else view.first_coverage
                _require(matrix.cell(i, j) == target, "Incorrect matrix orientation.")


def check_similarity(statistics: RunStatistics, report: SimilarityReport) -> None:
    """Check calculated results without preprocessing, changing data or logging text."""
    try:
        _check(statistics, report)
    except SimilarityConsistencyError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise SimilarityConsistencyError("Malformed similarity report.") from exc
