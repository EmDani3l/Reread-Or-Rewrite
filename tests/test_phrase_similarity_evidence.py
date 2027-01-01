"""Pair-local phrase evidence and shared frequency query behaviour."""

from math import sqrt
from typing import Any
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.ngram_statistics import NGramIndex
from analysis.run import ProcessedRun
from analysis.similarity import calculate_similarity

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def report(*items):
    return calculate_similarity(calculate_run_statistics(ProcessedRun(items, (), (), None)), check=True)


class TestPhraseEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = prepared("Red blue.", "RED\tblue.", "Black tea.", "Green tea.")
        cls.b = prepared("Red blue.", "Black tea.")
        cls.s = report(cls.a, cls.b, prepared("Green tea.", "Another phrase."))
        cls.v = cls.s.pair(0, 1).phrases.at(2)

    def keys(self, **options):
        return [r.key for r in self.v.frequencies(FrequencyQuery(**options))]

    def test_first_only_in_selected_pair(self):
        row, = self.v.evidence("first_only")
        self.assertEqual(row.key, ("green", "tea"))
        self.assertEqual(row.values(), (1, 0))
        self.assertEqual(row.second.spans, ())
        self.assertEqual(row.second.original_forms, ())
        self.assertEqual(row.contribution_points, 0)
        self.assertEqual(row.contribution_share, 0)
        self.assertEqual(self.v.union_count, 3)

    def test_shared_order(self):
        self.assertEqual([r.key for r in self.v.evidence()], [("red", "blue"), ("black", "tea")])
        self.assertEqual(self.v.evidence("second_only"), ())

    def test_word_and_sentence_positions(self):
        first = self.v.phrase(("red", "blue")).first
        self.assertEqual(first.starts, (0, 2))
        self.assertEqual(first.word_indices, ((0, 1), (2, 3)))
        self.assertEqual(first.sentence_indices, (0, 1))
        self.assertEqual(first.openings, 2)
        self.assertEqual(first.sentence_coverage, 50)

    def test_original_forms(self):
        first = self.v.phrase(("red", "blue")).first
        self.assertEqual(first.original_forms, ("Red blue", "RED\tblue"))
        self.assertEqual(tuple(s.extract(self.a.original_text) for s in first.spans), first.original_forms)

    def test_normalised_highlights(self):
        a, b = prepared("Colour chart.", "Color chart."), prepared("Color chart.")
        v = report(a, b).pair(0, 1).phrases.at(2, "normalised")
        row, = v.evidence()
        self.assertEqual(row.key, ("color", "chart"))
        self.assertEqual(row.first.original_forms, ("Colour chart", "Color chart"))
        self.assertEqual(row.values(), (2, 1))

    def test_every_overlap(self):
        a = prepared("go go go go")
        row = report(a, prepared("go go")).pair(0, 1).phrases.at(2).phrase(("go", "go"))
        self.assertEqual(row.first.starts, (0, 1, 2))
        self.assertEqual([s.extract(a.original_text) for s in row.first.spans], ["go go"] * 3)

    def test_frequency_units(self):
        row = self.v.phrase(("black", "tea"))
        self.assertEqual(row.values(), (1, 1))
        self.assertEqual(row.values(10), (1.25, 2.5))
        self.assertEqual(row.values(25), (3.125, 6.25))
        self.assertEqual(row.difference("raw"), 0)
        self.assertEqual(row.difference(10), 1.25)
        self.assertEqual(row.difference(), 3.125)
        self.assertEqual(row.absolute_difference(), 3.125)

    def test_full_denominator_with_exclusions(self):
        a = prepared("green tea 43", numbers=("43",))
        row, = report(a, prepared("green tea")).pair(0, 1).phrases.at(2).evidence()
        self.assertEqual(row.values(10), (10 / 3, 5))
        self.assertAlmostEqual(row.difference(10), 5 / 3)

    def test_contributions(self):
        row = self.v.phrase(("red", "blue"))
        self.assertEqual(row.product, 2)
        self.assertAlmostEqual(row.contribution, 2 / sqrt(12))
        self.assertAlmostEqual(row.contribution_points, 200 / sqrt(12))
        self.assertAlmostEqual(row.contribution_share, 200 / 3)

    def test_disjoint(self):
        for row in self.s.pair(1, 2).phrases.at(2).frequencies():
            self.assertEqual((row.product, row.contribution, row.contribution_points), (0, 0, 0))
            self.assertIsNone(row.contribution_share)

    def test_unavailable(self):
        v = report(prepared(""), self.b).pair(0, 1).phrases.at(2)
        row = v.frequencies()[0]
        self.assertEqual(row.values(), (0, 1))
        self.assertIsNone(row.difference())
        self.assertIsNone(row.absolute_difference())
        self.assertIsNone(row.contribution_points)
        self.assertIsNone(row.contribution_share)
        self.assertEqual(v.frequencies(FrequencyQuery(min_contribution=0)), ())

    def test_reverse(self):
        back = self.s.pair(1, 0).phrases.at(2)
        self.assertEqual(back, self.v.reversed())
        row, = back.evidence("second_only")
        self.assertEqual(row.values(), (0, 1))
        self.assertEqual(row.difference(), 3.125)
        self.assertEqual(row.second, self.v.evidence("first_only")[0].first)

    def test_default_order_and_ties(self):
        self.assertEqual(self.keys(), [("black", "tea"), ("green", "tea"), ("red", "blue")])
        self.assertEqual(self.keys(sort="difference_asc")[0], ("green", "tea"))
        self.assertEqual(self.keys(sort="difference_desc")[0], ("black", "tea"))
        self.assertEqual(self.keys(sort="contribution")[0], ("red", "blue"))

    def test_direction(self):
        self.assertEqual(self.keys(direction="first"), [("green", "tea")])
        self.assertEqual(self.keys(direction="second"), [("black", "tea")])
        self.assertEqual(self.keys(direction="equal"), [("red", "blue")])
        self.assertEqual(self.keys(direction="equal", unit="raw"), [("black", "tea")])

    def test_thresholds(self):
        self.assertEqual(self.keys(min_combined=2, min_difference=3.125), [("black", "tea")])
        self.assertEqual(self.keys(min_difference=3.125, unit=10), [])
        self.assertEqual(self.keys(group="shared", min_contribution=30), [("red", "blue")])

    def test_paging(self):
        self.assertEqual(self.keys(group="shared", limit=1) + self.keys(group="shared", offset=1),
                         self.keys(group="shared"))
        self.assertEqual(self.keys(offset=3), [])
        self.assertEqual(self.v.evidence(limit=1) + self.v.evidence(offset=1), self.v.evidence())

    def test_only_returned_rows_expand(self):
        with patch.object(NGramIndex, "cell", autospec=True, side_effect=NGramIndex.cell) as cell:
            v = report(self.a, self.b).pair(0, 1).phrases.at(2)
            self.assertEqual(cell.call_count, 0)
            v.frequencies(FrequencyQuery(offset=1, limit=1))
            self.assertEqual(cell.call_count, 2)

    def test_invalid_keys(self):
        with self.assertRaises(KeyError):
            self.v.phrase(("another", "phrase"))
        invalid: tuple[Any, ...] = ("ab", ["red", "blue"], ("red",), ("red", 0), None)
        for key in invalid:
            with self.assertRaises(ValueError):
                self.v.phrase(key)

    def test_invalid_evidence(self):
        bad: Any = "universal"
        with self.assertRaises(ValueError):
            self.v.evidence(bad)
        with self.assertRaises(ValueError):
            self.v.evidence(offset=-1)
        with self.assertRaises(ValueError):
            self.v.evidence(limit=0)
