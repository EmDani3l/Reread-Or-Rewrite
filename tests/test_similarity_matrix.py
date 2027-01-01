"""Symmetry, direction and unavailable values in the original input order."""

from typing import Any
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.run import ProcessedRun
from analysis.similarity import calculate_similarity
from analysis.similarity_matrix import METRICS

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def matrix_report(*passages):
    return calculate_similarity(calculate_run_statistics(ProcessedRun(passages, (), (), None)), check=True)


class TestSimilarityMatrix(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = prepared("red")
        cls.b = prepared("red blue")
        cls.c = prepared("blue green")
        cls.report = matrix_report(cls.a, cls.b, cls.c)

    def test_jaccard(self):
        m = self.report.matrix("wording_jaccard")
        self.assertEqual(m.values, ((1, 0.5, 0), (0.5, 1, 1 / 3), (0, 1 / 3, 1)))
        self.assertEqual(m.percentages[0], (100, 50, 0))

    def test_directional(self):
        m = self.report.matrix("wording_coverage")
        self.assertEqual(m.values, ((1, 1, 0), (0.5, 1, 0.5), (0, 0.5, 1)))

    def test_content(self):
        s = matrix_report(prepared("colour chart"), prepared("color"))
        self.assertEqual(s.matrix("content_coverage").percentages, ((100, 50), (100, 100)))
        self.assertEqual(s.matrix("content_jaccard").percentages, ((100, 50), (50, 100)))
        self.assertEqual(s.matrix("wording_jaccard").percentages, ((100, 0), (0, 100)))

    def test_stop_word_diagonal(self):
        s = matrix_report(prepared("the and of"), self.a)
        self.assertEqual(s.matrix("wording_jaccard").values, ((1, 0), (0, 1)))
        for m in (s.matrix("content_jaccard"), s.matrix("content_coverage")):
            self.assertEqual(m.values, ((None, None), (None, 1)))
            self.assertEqual(m.cell(0, 0).reason, "no_vocabulary_both")
            self.assertEqual(m.cell(0, 1).reason, "no_vocabulary_first")
            self.assertEqual(m.cell(1, 0).reason, "no_vocabulary_second")

    def test_both_empty(self):
        p = prepared("43", numbers=("43",))
        s = matrix_report(p, p)
        for metric in METRICS:
            self.assertEqual(s.matrix(metric).values, ((None, None), (None, None)))

    def test_six_columns_including_duplicates(self):
        s = matrix_report(self.a, self.c, self.b, self.c, self.b, self.a)
        self.assertEqual(s.pair_count, 15)
        for metric in METRICS:
            m = s.matrix(metric)
            self.assertEqual(len(m.scores), 6)
            self.assertTrue(all(len(row) == 6 for row in m.scores))
            self.assertEqual(m.scores[0], m.scores[5])
            self.assertEqual(m.cell(1, 3).value, 1)

    def test_permutation(self):
        other = matrix_report(self.c, self.a, self.b)
        for metric in METRICS:
            old, new = self.report.matrix(metric), other.matrix(metric)
            for i, a in enumerate((2, 0, 1)):
                for j, b in enumerate((2, 0, 1)):
                    self.assertEqual(old.cell(a, b), new.cell(i, j))

    def test_unknown_metric(self):
        invalid: Any = "unknown"
        with self.assertRaises(ValueError):
            self.report.matrix(invalid)

    def test_invalid_coordinates(self):
        m = self.report.matrix("wording_jaccard")
        for i, j in ((0, -1), (3, 0), (True, 1)):
            with self.assertRaises(ValueError):
                m.cell(i, j)

    def test_no_rescoring(self):
        with patch("analysis.similarity.compare_vocabulary", side_effect=AssertionError("rescored")):
            for metric in METRICS:
                self.report.matrix(metric)
            self.report.pair(1, 0)
