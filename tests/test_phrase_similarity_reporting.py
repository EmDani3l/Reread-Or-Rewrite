"""Report integration, caching, matrix orientation and malformed results."""

from dataclasses import replace
from typing import Any
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.ngrams import DiscoveryConfig
from analysis.phrase_filters import PhraseQuery
from analysis.phrase_similarity import PhraseVector
from analysis.run import ProcessedRun
from analysis.similarity import calculate_similarity
from analysis.similarity_consistency import SimilarityConsistencyError, check_similarity
from analysis.similarity_matrix import PHRASE_METRICS
from analysis.similarity_scores import SimilarityScore
from analysis.similarity_version import SIMILARITY_VERSION

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def statistics(*items, config=DiscoveryConfig()):
    return calculate_run_statistics(ProcessedRun(items, (), (), None), discovery=config)


class TestPhraseReporting(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = prepared("green tea")
        cls.b = prepared("green tea black tea")
        cls.c = prepared("tea")
        cls.stats = statistics(cls.a, cls.b, cls.c)
        cls.s = calculate_similarity(cls.stats, check=True)

    def test_metadata(self):
        self.assertEqual(self.s.metadata.similarity_version, SIMILARITY_VERSION)
        self.assertEqual(self.s.metadata.statistics, self.stats.metadata)
        self.assertEqual(self.s.pair(0, 1).phrases.config, self.stats.metadata.discovery)

    def test_default_matrix(self):
        m = self.s.phrase_matrix(2)
        self.assertEqual((m.n, m.view, m.metric), (2, "wording", "jaccard"))
        self.assertEqual(m.values, ((1, 1/3, None), (1/3, 1, None), (None, None, None)))

    def test_directional_matrix(self):
        m = self.s.phrase_matrix(2, metric="coverage")
        self.assertEqual(m.values, ((1, 1, None), (1/3, 1, None), (None, None, None)))
        self.assertEqual(m.percentages[0], (100, 100, None))

    def test_matrix_empty_orientation(self):
        for metric in PHRASE_METRICS:
            m = self.s.phrase_matrix(2, "normalised", metric)
            self.assertEqual(m.cell(0, 2).reason, "no_ngrams_second")
            self.assertEqual(m.cell(2, 0).reason, "no_ngrams_first")
            self.assertEqual(m.cell(2, 2).reason, "no_ngrams_both")
            self.assertEqual(self.s.phrase_matrix(3, metric=metric).cell(0, 2).reason, "no_ngrams_both")

    def test_six_passages_all_matrices(self):
        items = (self.a, self.b, self.a, self.c, self.b, prepared("colour chart"))
        s = calculate_similarity(statistics(*items, config=DiscoveryConfig(2, 10)), check=True)
        self.assertEqual(s.pair_count, 15)
        for view in ("wording", "normalised"):
            for n in range(2, 11):
                for metric in PHRASE_METRICS:
                    m = s.phrase_matrix(n, view, metric)
                    self.assertEqual(len(m.scores), 6)
                    self.assertEqual(m.scores[0], m.scores[2])
                    for pair in s.pairs:
                        i, j = pair.positions.first, pair.positions.second
                        v = pair.phrases.at(n, view)
                        target = {"jaccard": v.jaccard, "coverage": v.first_coverage, "cosine": v.cosine}
                        self.assertEqual(m.cell(i, j), target[metric])
                        back = v.second_coverage if metric == "coverage" else target[metric]
                        self.assertEqual(m.cell(j, i), back.reversed())

    def test_duplicate_empty(self):
        s = calculate_similarity(statistics(self.c, self.c), check=True)
        for metric in PHRASE_METRICS:
            self.assertEqual(s.phrase_matrix(2, metric=metric).values, ((None, None), (None, None)))

    def test_permutation(self):
        other = calculate_similarity(statistics(self.b, self.c, self.a), check=True)
        self.assertEqual(other.pair(0, 2).phrases, self.s.pair(1, 0).phrases)
        self.assertEqual(other.pair(2, 0).phrases, self.s.pair(0, 1).phrases)

    def test_unrelated_passages(self):
        s = calculate_similarity(statistics(self.a, self.b, prepared("green tea green tea")), check=True)
        self.assertEqual(self.s.pair(0, 1).phrases, s.pair(0, 1).phrases)

    def test_reuse_indexes_and_vectors(self):
        stats = statistics(self.a, self.b, self.a, self.b)
        with patch.object(PhraseVector, "build", wraps=PhraseVector.build) as build:
            s = calculate_similarity(stats, check=True)
        self.assertEqual(build.call_count, 8)
        a = s.pair(0, 1).phrases
        self.assertIs(a.at(2), a.at(2, "normalised"))
        self.assertIs(a.at(2), s.pair(2, 3).phrases.at(2))
        self.assertIs(a.at(2).first.index, stats.passages[0].discovery.at(2))
        self.assertIs(a.at(2).first, s.pair(1, 2).phrases.at(2).second)
        self.assertIs(a.at(2).second, s.pair(1, 2).phrases.at(2).first)

    def test_no_rescoring(self):
        with patch("analysis.phrase_similarity._compare", side_effect=AssertionError("rescored")):
            self.s.pair(1, 0).phrases.at(2).frequencies(FrequencyQuery(limit=1))
            self.s.phrase_matrix(2, metric="cosine")
            check_similarity(self.stats, self.s)

    def test_display_independence(self):
        self.stats.discovery.rows(PhraseQuery(kind="shared", condensed=True, limit=1))
        self.s.pair(1, 0).phrases.at(2).frequencies(FrequencyQuery(group="first_only", limit=1))
        self.assertEqual(self.s, calculate_similarity(self.stats))

    def test_extended_matches_separate(self):
        text = prepared("red blue black white green pink brown")
        stats = statistics(text, text, config=DiscoveryConfig(2, 2))
        self.assertIsNotNone(stats.discovery.longest_shared(0, 1))
        s = calculate_similarity(stats, check=True)
        self.assertEqual(s.pair(0, 1).phrases.at(2).union_count, 6)
        with self.assertRaises(ValueError):
            s.phrase_matrix(7)

    def test_invalid_requests(self):
        bad: tuple[Any, ...] = (True, 0, 1, 2.0, 6, "2", None)
        for n in bad:
            with self.assertRaises(ValueError):
                self.s.phrase_matrix(n)
            with self.assertRaises(ValueError):
                self.s.pair(0, 1).phrases.at(n)
        invalid: Any = "content"
        with self.assertRaises(ValueError):
            self.s.phrase_matrix(2, invalid)
        with self.assertRaises(ValueError):
            self.s.phrase_matrix(2, metric=invalid)
        with self.assertRaises(ValueError):
            self.s.phrase_matrix(2).cell(-1, 1)

    def test_stale_discovery(self):
        for passages in (self.stats.passages[:2], tuple(reversed(self.stats.passages))):
            with self.assertRaises(ValueError):
                calculate_similarity(replace(self.stats, passages=passages))

    def reject(self, i, **changes):
        pairs = list(self.s.pairs)
        pair = pairs[i]
        p = pair.phrases
        altered = (replace(p.wording[0], **changes), *p.wording[1:])
        pairs[i] = replace(pair, phrases=replace(p, wording=altered))
        with self.assertRaises(SimilarityConsistencyError):
            check_similarity(self.stats, replace(self.s, pairs=tuple(pairs)))

    def test_corrupt_counts(self):
        for count in (0, True, 2):
            self.reject(0, shared_count=count)

    def test_corrupt_dot_or_cosine(self):
        summary = self.s.pairs[0].phrases.at(2).frequency_summary
        self.reject(0, frequency_summary=replace(summary, dot_product=0))
        self.reject(0, frequency_summary=replace(summary, score=SimilarityScore(0.8)))

    def test_corrupt_vector(self):
        a = self.s.pairs[0].phrases.at(2).first
        self.reject(0, first=replace(a, total=3))
        self.reject(0, first=replace(a, squared_magnitude=2))
        self.reject(0, first=replace(a, magnitude=2.0))
        self.reject(0, first=self.s.pairs[0].phrases.at(2).second)

    def test_corrupt_coverage(self):
        self.reject(0, first_coverage=SimilarityScore(0.5))
        self.reject(0, second_coverage=SimilarityScore(1.0))
        self.reject(0, jaccard=SimilarityScore(1.0))

    def test_corrupt_missing_reason(self):
        self.reject(1, jaccard=SimilarityScore(None, "no_vocabulary_second"))
        self.reject(1, first_coverage=SimilarityScore(None, "no_ngrams_first"))
        self.reject(1, second_coverage=SimilarityScore(0.0))

    def test_wrong_configuration(self):
        p = self.s.pairs[0]
        bad = replace(p, phrases=replace(p.phrases, config=DiscoveryConfig(3, 6)))
        with self.assertRaises(SimilarityConsistencyError):
            check_similarity(self.stats, replace(self.s, pairs=(bad, *self.s.pairs[1:])))
