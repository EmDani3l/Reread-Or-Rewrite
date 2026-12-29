"""Hand-counted windows, raw source evidence and optional diagnostics."""

from dataclasses import replace
from typing import Any
from unittest import TestCase

from analysis.descriptive import calculate_passage_statistics
from analysis.statistics_consistency import StatisticsConsistencyError, check_passage_statistics

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


class TestNGramStatistics(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = prepared("Red blue red blue red.", "RED\tblue sky.", "Away.")
        cls.s = calculate_passage_statistics(cls.p, check=True)
        cls.table = cls.s.discovery.at(2)
        cls.cell = cls.table.cell(("red", "blue"))

    def test_frequencies(self):
        t = self.table
        self.assertEqual((t.total, t.distinct, t.repeated, t.additional_occurrences), (6, 3, 2, 3))
        self.assertEqual((t.diversity, t.repetition_rate), (50, 50))

    def test_most_frequent(self):
        self.assertEqual(self.table.highest_frequency, 3)
        self.assertEqual(self.table.most_frequent, (("red", "blue"),))

    def test_ties(self):
        d = calculate_passage_statistics(prepared("z y x")).discovery
        self.assertEqual(d.at(2).most_frequent, (("y", "x"), ("z", "y")))

    def test_empty(self):
        t = calculate_passage_statistics(prepared("")).discovery.at(2)
        self.assertEqual((t.total, t.distinct, t.highest_frequency, t.most_frequent), (0, 0, 0, ()))
        self.assertIsNone(t.diversity)
        self.assertIsNone(t.repetition_rate)
        self.assertIsNone(t.cell(("x", "y")).rate(10))

    def test_overlaps(self):
        d = calculate_passage_statistics(prepared("go go go go")).discovery
        self.assertEqual(d.at(2).positions[("go", "go")], (0, 1, 2))
        self.assertEqual(d.at(3).positions[("go",) * 3], (0, 1))
        self.assertEqual(d.at(4).positions[("go",) * 4], (0,))

    def test_evidence(self):
        self.assertEqual(self.cell.word_indices, ((0, 1), (2, 3), (5, 6)))
        self.assertEqual(self.cell.original_forms, ("Red blue", "red blue", "RED\tblue"))
        self.assertEqual([s.extract(self.p.original_text) for s in self.cell.spans],
                         ["Red blue", "red blue", "RED\tblue"])

    def test_sentence_coverage(self):
        self.assertEqual(self.cell.openings, 2)
        self.assertEqual(self.cell.sentence_indices, (0, 1))
        self.assertAlmostEqual(self.cell.sentence_coverage or 0, 200 / 3)

    def test_content(self):
        self.assertEqual(self.cell.content_counts, (2, 2, 2))

    def test_units(self):
        self.assertEqual(self.cell.rate(), 3)
        self.assertEqual(self.cell.rate(10), 30 / 9)
        self.assertEqual(self.cell.rate(25), 75 / 9)

    def test_denominator_includes_exclusions(self):
        p = prepared("red blue 42", numbers=("42",))
        c = calculate_passage_statistics(p).discovery.at(2).cell(("red", "blue"))
        self.assertEqual(c.rate(10), 10 / 3)

    def test_missing_phrase(self):
        c = self.table.cell(("absent", "phrase"))
        self.assertEqual((c.count, c.rate(25), c.spans, c.openings), (0, 0, (), 0))

    def test_wrong_key_length(self):
        with self.assertRaises(ValueError):
            self.table.cell(("red",))

    def test_read_only(self):
        positions: Any = self.table.positions
        with self.assertRaises(TypeError):
            positions["red", "blue"] = ()

    def test_corrupt_index(self):
        d = self.s.discovery
        t = replace(self.table, positions={("red", "blue"): (0, 2, 4)})
        bad = replace(d, wording=(t, *d.wording[1:]))
        with self.assertRaises(StatisticsConsistencyError):
            check_passage_statistics(self.p, replace(self.s, discovery=bad))
