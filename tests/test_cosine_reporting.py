"""Cosine matrices, cached input statistics, query isolation and consistency checks."""

from dataclasses import replace
from math import sqrt
from unittest import TestCase
from unittest.mock import patch

from analysis.cosine import sparse_overlap
from analysis.descriptive import calculate_run_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.run import ProcessedRun
from analysis.similarity import calculate_similarity
from analysis.similarity_consistency import SimilarityConsistencyError, check_similarity
from analysis.similarity_matrix import METRICS
from analysis.similarity_scores import SimilarityScore
from analysis.similarity_version import SIMILARITY_VERSION

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


class TestCosineReporting(TestCase):
    @classmethod
    def setUpClass(cls):
        a = prepared("red red blue")
        items = (a, prepared("blue green"), a, prepared("the and of"),
                 prepared("43", numbers=("43",)), prepared("cat"))
        cls.stats = calculate_run_statistics(ProcessedRun(items, (), (), None), check=True)
        cls.report = calculate_similarity(cls.stats, check=True)

    def test_metadata(self):
        self.assertEqual(self.report.metadata.similarity_version, SIMILARITY_VERSION)
        self.assertEqual(self.report.metadata.statistics, self.stats.metadata)

    def test_all_pairs(self):
        self.assertEqual(self.report.pair_count, 15)
        self.assertIn("wording_cosine", METRICS)
        self.assertIn("content_cosine", METRICS)
        for name in ("wording_cosine", "content_cosine"):
            matrix = self.report.matrix(name)
            for i in range(6):
                for j in range(6):
                    if i == j:
                        continue
                    pair = self.report.pair(i, j)
                    view = pair.content if name == "content_cosine" else pair.wording
                    self.assertEqual(matrix.cell(i, j), view.cosine)
                    self.assertEqual(matrix.cell(i, j), matrix.cell(j, i).reversed())

    def test_diagonals(self):
        for name, empty in (("wording_cosine", {4}), ("content_cosine", {3, 4})):
            m = self.report.matrix(name)
            for i in range(6):
                self.assertEqual(m.percentages[i][i], None if i in empty else 100)
                self.assertEqual(m.cell(i, i).reason, "no_vocabulary_both" if i in empty else None)

    def test_different_metrics(self):
        s = self.report
        self.assertAlmostEqual(s.matrix("wording_cosine").values[0][1], 1 / sqrt(10))
        self.assertEqual(s.matrix("wording_jaccard").values[0][1], 1 / 3)
        self.assertEqual(s.matrix("wording_coverage").values[0][1], 1 / 2)

    def test_reasons(self):
        m = self.report.matrix("content_cosine")
        self.assertEqual(m.cell(3, 4).reason, "no_vocabulary_both")
        self.assertEqual(m.cell(3, 0).reason, "no_vocabulary_first")
        self.assertEqual(m.cell(0, 3).reason, "no_vocabulary_second")
        self.assertEqual(self.report.matrix("wording_cosine").cell(0, 3).value, 0)

    def test_reverse_magnitudes(self):
        v = self.report.pair(1, 0).wording
        self.assertEqual((v.first_magnitude, v.second_magnitude), (sqrt(2), sqrt(5)))
        self.assertEqual(v.dot_product, 1)
        self.assertEqual(v.reversed(), self.report.pair(0, 1).wording)

    def test_duplicate(self):
        v = self.report.pair(0, 2).wording
        self.assertIs(v.first, v.second)
        self.assertEqual((v.dot_product, v.cosine.value), (5, 1))
        self.assertEqual(v.term("red").contribution_points, 80)

    def test_unrelated_passages_do_not_change_scores(self):
        # Build the corresponding two-passage discovery tables as well.
        items = (prepared("red red blue"), prepared("blue green"))
        stats = calculate_run_statistics(ProcessedRun(items, (), (), None))
        self.assertEqual(calculate_similarity(stats, check=True).pair(0, 1), self.report.pair(0, 1))

    def test_metrics_and_evidence_reuse_counts(self):
        with patch("analysis.similarity_evidence.sqrt", wraps=sqrt) as norm, \
                patch("analysis.vocabulary_similarity.sparse_overlap", wraps=sparse_overlap) as overlap, \
                patch("analysis.similarity_evidence.sparse_overlap", side_effect=AssertionError):
            report = calculate_similarity(self.stats, check=True)
            for name in METRICS:
                report.matrix(name)
            v = report.pair(1, 0).wording
            v.term("blue")
            v.frequencies(FrequencyQuery(sort="contribution", limit=1))
            v.evidence()
        self.assertEqual(norm.call_count, 2 * 5)
        self.assertEqual(overlap.call_count, 2 * 15)

    def test_reject_incorrect_magnitude(self):
        for name, value in (("squared_magnitude", 4), ("magnitude", 2.0)):
            s = calculate_similarity(self.stats)
            object.__setattr__(s.inputs[0].content, name, value)
            with self.assertRaises(SimilarityConsistencyError):
                check_similarity(self.stats, s)

    def reject_summary(self, index, **changes):
        pairs = list(self.report.pairs)
        pair = pairs[index]
        summary = replace(pair.content.frequency_summary, **changes)
        pairs[index] = replace(pair, content=replace(pair.content, frequency_summary=summary))
        with self.assertRaises(SimilarityConsistencyError):
            check_similarity(self.stats, replace(self.report, pairs=tuple(pairs)))

    def test_reject_incorrect_dot(self):
        for dot in (0, -1, 2, True, 1.0):
            self.reject_summary(0, dot_product=dot)

    def test_reject_incorrect_score(self):
        self.reject_summary(0, score=SimilarityScore(0.5))
        self.reject_summary(1, score=SimilarityScore(0.99999999999999))
        self.reject_summary(4, score=SimilarityScore(0.00000000001))

    def test_reject_incorrect_availability(self):
        self.reject_summary(0, score=SimilarityScore(None, "no_vocabulary_first"))
        self.reject_summary(2, score=SimilarityScore(None, "no_vocabulary_first"))
        self.reject_summary(2, score=SimilarityScore(0.0))
