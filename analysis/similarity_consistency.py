"""Verify a similarity report using the source vocabulary and phrase indexes."""

from math import isclose, sqrt

from .descriptive import RunStatistics
from .ngram_statistics import NGramIndex
from .ngrams import View
from .phrase_similarity import PhraseComparison, PhraseVector
from .similarity import SimilarityReport
from .similarity_evidence import ComparisonInputs, VocabularyIndex
from .similarity_matrix import METRICS, PHRASE_METRICS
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
    squared = sum(e.frequency * e.frequency for e in original.entries)
    _require(type(index.squared_magnitude) is int and index.squared_magnitude == squared
             and index.magnitude == sqrt(squared), "Incorrect frequency magnitude.")
    _require(sum(e.frequency for e in original.entries) == original.total_terms,
             "Vocabulary frequency total disagrees.")
    for entry in original.entries:
        _require(index.entries.get(entry.term) is entry and entry.frequency > 0
                 and entry.written_word_count == len(index.source.words)
                 and all(0 <= i < entry.written_word_count for i in entry.word_indices),
                 "Invalid term frequency or source evidence.")


def _relationships(view: VocabularyComparison | PhraseComparison) -> None:
    """Verify relationships common to both sets of scores, using exact counts first."""
    shared = view.shared_count
    _require(view.union_count == shared + view.first_only_count + view.second_only_count
             and 0 <= shared <= min(view.first_count, view.second_count)
             and (view.dot_product > 0) == (shared > 0), "Inconsistent overlap counts.")
    if not view.first_count or not view.second_count:
        return  # The view-specific checks verify the exact missing-input reason.
    scores = (view.jaccard, view.first_coverage, view.second_coverage, view.cosine)
    for score in scores:
        _require(type(score.value) in (float, int) and score.value is not None
                 and 0 <= score.value <= 1 and (score.value > 0) == (shared > 0),
                 "Invalid available score or zero-overlap relationship.")
    j, a, b = view.jaccard.value, view.first_coverage.value, view.second_coverage.value
    _require(j is not None and a is not None and b is not None and j <= min(a, b)
             and (j == 1) == (shared == view.union_count)
             and (a == 1) == (shared == view.first_count)
             and (b == 1) == (shared == view.second_count), "Inconsistent directional coverage.")
    squared = view.dot_product ** 2
    bound = view.first.squared_magnitude * view.second.squared_magnitude
    _require(squared <= bound and (squared != bound or (view.cosine.value == 1 and j == 1)),
             "Invalid proportional frequency vectors.")


def _scores(view: VocabularyComparison, a: VocabularyIndex, b: VocabularyIndex) -> None:
    _require(view.first is a and view.second is b, "Incorrect comparison orientation.")
    left, right = set(a.entries), set(b.entries)
    common = left & right
    shared = len(common)
    dot = sum(a.entries[t].frequency * b.entries[t].frequency for t in common)
    _require(type(view.dot_product) is int and view.dot_product == dot,
             "Incorrect frequency dot product.")
    union = len(left | right)
    _require(type(view.shared_count) is int and view.shared_count == shared
             and view.union_count == union and view.first_only_count == len(left - right)
             and view.second_only_count == len(right - left), "Invalid vocabulary counts.")
    _relationships(view)
    scores = (view.jaccard, view.first_coverage, view.second_coverage)
    if not left or not right:
        reason = ("no_vocabulary_both" if not left and not right
                  else "no_vocabulary_second" if left else "no_vocabulary_first")
        _require(all(s.value is None and s.reason == reason for s in (*scores, view.cosine)),
                 "Incorrect unavailable score or reason.")
        return
    bound = a.squared_magnitude * b.squared_magnitude
    value = view.cosine.value
    _require(dot * dot <= bound and view.cosine.reason is None and value is not None
             and 0 <= value <= 1 and isclose(value, dot / sqrt(bound), rel_tol=1e-12)
             and (dot * dot != bound or value == 1.0), "Incorrect cosine similarity.")
    for score, denominator in zip(scores, (union, len(left), len(right)), strict=True):
        _require(score.reason is None and score.value is not None and 0 <= score.value <= 1
                 and isclose(score.value * denominator, shared, rel_tol=1e-12),
                 "Score disagrees with the vocabulary sets.")


def _phrase_scores(result: PhraseComparison, a: NGramIndex, b: NGramIndex, shared: int) -> None:
    left, right = a.positions, b.positions
    common = left.keys() & right.keys()
    dot = sum(len(left[k]) * len(right[k]) for k in common)
    _require(type(result.shared_count) is int and result.shared_count == shared == len(common)
             and result.union_count == len(left.keys() | right.keys())
             and result.first_only_count == len(left) - shared
             and result.second_only_count == len(right) - shared,
             "Incorrect distinct phrase counts.")
    _require(type(result.dot_product) is int and result.dot_product == dot,
             "Incorrect phrase dot product.")
    _relationships(result)
    scores = (result.jaccard, result.first_coverage, result.second_coverage, result.cosine)
    if not left or not right:
        reason = ("no_ngrams_both" if not left and not right
                  else "no_ngrams_second" if left else "no_ngrams_first")
        _require(all(score.value is None and score.reason == reason for score in scores),
                 "Incorrect unavailable phrase score.")
        return
    bound = result.first.squared_magnitude * result.second.squared_magnitude
    expected = (shared / result.union_count, shared / len(left), shared / len(right), dot / sqrt(bound))
    for score, target in zip(scores, expected, strict=True):
        _require(score.reason is None and score.value is not None and 0 <= score.value <= 1
                 and isclose(score.value, target, rel_tol=1e-12)
                 and (target != 1 or score.value == 1), "Incorrect phrase similarity.")


def _phrases(statistics: RunStatistics, report: SimilarityReport) -> None:
    discovery = statistics.discovery
    config = statistics.metadata.discovery
    size = report.passage_count
    _require(discovery.config == config and len(discovery.passages) == size
             and all(p.discovery is d and d.config == config
                     for p, d in zip(statistics.passages, discovery.passages, strict=True)),
             "Incorrect phrase discovery inputs.")
    for pair in report.pairs:
        _require(pair.phrases.config == config and len(pair.phrases.wording)
                 == len(pair.phrases.normalised) == len(config.lengths), "Incorrect phrase lengths.")

    seen: dict[int, PhraseVector] = {}
    views: tuple[View, ...] = ("wording", "normalised")
    for view in views:
        for n in config.lengths:
            table = discovery.at(n, view)
            _require(len(table.indexes) == len(table.pair_counts) == size
                     and all(len(row) == size for row in table.pair_counts),
                     "Incorrect discovery comparison dimensions.")
            matrices = tuple(report.phrase_matrix(n, view, m) for m in PHRASE_METRICS)
            for metric, matrix in zip(PHRASE_METRICS, matrices, strict=True):
                _require((matrix.metric, matrix.n, matrix.view) == (metric, n, view)
                         and len(matrix.scores) == size and all(len(row) == size for row in matrix.scores),
                         "Incorrect phrase matrix settings or dimensions.")
                for i, index in enumerate(table.indexes):
                    target = (SimilarityScore(1.0) if index.distinct
                              else SimilarityScore(None, "no_ngrams_both"))
                    _require(matrix.cell(i, i) == target, "Incorrect phrase diagonal.")

            for pair in report.pairs:
                i, j = pair.positions.first, pair.positions.second
                result = pair.phrases.at(n, view)
                for position, vector in ((i, result.first), (j, result.second)):
                    index = statistics.passages[position].discovery.at(n, view)
                    _require(index is vector.index and index is table.indexes[position] and index.n == n
                             and index.source is statistics.passages[position].discovery.source,
                             "Incorrect phrase index or orientation.")
                    if id(index) in seen:
                        _require(seen[id(index)] is vector, "Phrase index measured twice.")
                        continue
                    seen[id(index)] = vector
                    squared = sum(len(v) ** 2 for v in index.positions.values())
                    _require(type(vector.total) is int and vector.total == index.total
                             and type(vector.squared_magnitude) is int and vector.squared_magnitude == squared
                             and vector.magnitude == sqrt(squared), "Incorrect phrase vector.")
                _require(table.shared_count(i, j) == table.shared_count(j, i),
                         "Asymmetric discovery counts.")
                _phrase_scores(result, table.indexes[i], table.indexes[j], table.shared_count(i, j))
                forward = (result.jaccard, result.cosine, result.first_coverage)
                backward = (result.jaccard, result.cosine, result.second_coverage)
                for m, a, b in zip(matrices, forward, backward, strict=True):
                    _require(m.cell(i, j) == a and m.cell(j, i) == b.reversed(),
                             "Incorrect phrase matrix orientation.")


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

    _phrases(statistics, report)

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
                item = report.pair(min(i, j), max(i, j))
                view = item.wording if wording else item.content
                if i > j:
                    view = view.reversed()
                if metric.endswith("_cosine"):
                    target = view.cosine
                elif metric.endswith("_jaccard"):
                    target = view.jaccard
                else:
                    target = view.first_coverage
                _require(matrix.cell(i, j) == target, "Incorrect matrix orientation.")


def check_similarity(statistics: RunStatistics, report: SimilarityReport, *, evidence: bool = False) -> None:
    """Check calculated results without preprocessing, changing data or logging text."""
    try:
        _check(statistics, report)
        if evidence:
            from .similarity_audit import audit_evidence
            audit_evidence(statistics, report)
    except SimilarityConsistencyError:
        raise
    except (ArithmeticError, AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise SimilarityConsistencyError("Malformed similarity report.") from exc
