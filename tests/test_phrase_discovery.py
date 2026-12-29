"""Submitted positions, exact duplicates, shared counts and consistency."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.phrase_discovery import compare_discoveries
from analysis.run import ProcessedRun
from analysis.statistics_consistency import StatisticsConsistencyError, check_run_statistics

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


class TestPhraseDiscovery(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.submission = ProcessedRun((
            prepared("red blue. red blue. new day. pink sky. pink sky."),
            prepared("red blue. new day. blue sky."),
            prepared("red blue. bright sun."),
        ), (), (), None)
        cls.s = calculate_run_statistics(cls.submission, check=True)
        cls.table = cls.s.discovery.at(2)

    def test_union(self):
        t = self.table
        self.assertEqual((t.union, t.shared, t.universal, t.partial), (5, 2, 1, 1))
        self.assertEqual(t.exclusive, (1, 1, 1))
        self.assertEqual(t.exclusive_repeated, (1, 0, 0))

    def test_pairwise_intersections(self):
        t = self.table
        self.assertEqual([t.shared_count(i, j) for i, j in [(0, 1), (1, 0), (0, 2), (1, 2)]],
                         [2, 2, 1, 1])

    def test_invalid_pair(self):
        for i, j in [(1, 1), (-1, 2), (2, 3), (0, True)]:
            with self.assertRaises(ValueError):
                self.table.shared_count(i, j)

    def test_repeated_and_universal(self):
        row = self.table.row(("red", "blue"))
        self.assertEqual(row.counts, (2, 1, 1))
        self.assertEqual((row.total, row.coverage, row.distinct_sources), (4, 100, 3))
        self.assertTrue(row.repeated and row.universal and row.shared)
        self.assertFalse(row.partial or row.exclusive or row.singleton)

    def test_shared_once_each(self):
        row = self.table.row(("new", "day"))
        self.assertTrue(row.shared and row.partial)
        self.assertFalse(row.repeated or row.universal)
        self.assertEqual(row.counts, (1, 1, 0))
        self.assertEqual(row.coverage, 200 / 3)

    def test_aligned_rates(self):
        row = self.table.row(("new", "day"))
        self.assertEqual(row.passage_indices, (0, 1))
        self.assertEqual(row.values(), (1, 1, 0))
        self.assertEqual(row.values(10), (1, 10 / 6, 0))
        self.assertEqual(row.values(25), (2.5, 25 / 6, 0))

    def test_exclusive_repetition(self):
        row = self.table.row(("pink", "sky"))
        self.assertTrue(row.exclusive_repeated and row.exclusive and row.repeated)
        self.assertFalse(row.singleton or row.shared)

    def test_singleton(self):
        row = self.table.row(("bright", "sun"))
        self.assertTrue(row.singleton and row.exclusive)
        self.assertFalse(row.exclusive_repeated or row.shared)

    def test_missing_key(self):
        with self.assertRaises(KeyError):
            self.table.row(("lost", "key"))

    def test_duplicates_reuse_indexes(self):
        a, b, _ = self.submission.passages
        d = calculate_run_statistics(replace(self.submission, passages=(a, b, a)), check=True).discovery
        self.assertIs(d.passages[0], d.passages[2])
        row = d.at(2).row(("pink", "sky"))
        self.assertEqual((row.counts, row.distinct_sources, row.passage_count), ((2, 0, 2), 1, 2))

    def test_identical_but_separate_objects(self):
        p = prepared("new day")
        d = calculate_run_statistics(replace(self.submission, passages=(p, replace(p)))).discovery
        self.assertEqual(d.at(2).row(("new", "day")).distinct_sources, 1)

    def test_single_source(self):
        t = compare_discoveries((self.s.passages[0].discovery,)).at(2)
        self.assertEqual((t.shared, t.universal, t.exclusive), (0, 0, (3,)))
        self.assertFalse(t.row(("red", "blue")).universal)

    def test_view_selection(self):
        run = replace(self.submission, passages=(prepared("colour chart"), prepared("color chart")))
        d = calculate_run_statistics(run, check=True).discovery
        self.assertEqual(d.at(2).shared, 0)
        self.assertEqual(d.at(2, "normalised").shared, 1)
        self.assertEqual(d.at(2, "normalised").row(("color", "chart")).original_forms,
                         ("colour chart", "color chart"))
        self.assertEqual(d.at(2, "normalised").row(("color", "chart")).cells[0].original_forms,
                         ("colour chart",))

    def test_custom_settings(self):
        cfg = DiscoveryConfig(3, 7)
        s = calculate_run_statistics(self.submission, window_size=4, discovery=cfg, check=True)
        self.assertEqual(s.metadata.discovery, cfg)
        self.assertEqual(s.metadata.window_size, 4)
        self.assertEqual(s.discovery.at(7).union, 0)
        with self.assertRaises(ValueError):
            s.discovery.at(2)

    def test_incompatible_indexes(self):
        p = self.submission.passages[0]
        other = calculate_passage_statistics(p, discovery=DiscoveryConfig(2, 3))
        with self.assertRaises(ValueError):
            compare_discoveries((self.s.passages[0].discovery, other.discovery))

    def test_corrupt_counts(self):
        d = self.s.discovery
        bad = replace(d, wording=(replace(self.table, shared=8), *d.wording[1:]))
        with self.assertRaises(StatisticsConsistencyError):
            check_run_statistics(self.submission, replace(self.s, discovery=bad))

    def test_preparation_once(self):
        from analysis.phrase_matching import prepare_words
        with patch("analysis.descriptive.prepare_words", wraps=prepare_words) as prepare:
            calculate_passage_statistics(self.submission.passages[0])
        self.assertEqual(prepare.call_count, 1)

    def test_predefined_is_independent(self):
        p = prepared("In addition, we agree.", "In addition, we disagree.")
        s = calculate_passage_statistics(p, check=True)
        self.assertEqual(s.phrases.fixed.entry("in_addition").count, 2)
        self.assertEqual(s.discovery.at(2).cell(("in", "addition")).count, 2)
