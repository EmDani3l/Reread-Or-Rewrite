"""Corrupt one part at a time and test independent consistency relationships."""

from dataclasses import replace
from itertools import product
from random import Random
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.run import ProcessedRun
from analysis.statistics_consistency import (
    StatisticsConsistencyError, check_passage_statistics, check_run_statistics,
)

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


class TestLinguisticConsistency(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = prepared("Blue sky. Blue sky. Green field.", adjectives=("Blue", "Green"))
        cls.submission = ProcessedRun((cls.p, prepared("Blue sky."), cls.p), (), (), None)
        cls.s = calculate_run_statistics(cls.submission, check=True)

    def reject_run(self, **changes):
        with self.assertRaises(StatisticsConsistencyError) as caught:
            check_run_statistics(self.submission, replace(self.s, **changes))
        self.assertNotIn("Blue sky", str(caught.exception))

    def reject_index(self, **changes):
        s = self.s.passages[0]
        d = s.discovery
        bad = replace(d, wording=(replace(d.at(2), **changes), *d.wording[1:]))
        with self.assertRaises(StatisticsConsistencyError):
            check_passage_statistics(self.p, replace(s, discovery=bad))

    def reject_table(self, **changes):
        d = self.s.discovery
        bad = replace(d, wording=(replace(d.at(2), **changes), *d.wording[1:]))
        self.reject_run(discovery=bad)

    def test_version_and_limits(self):
        for change in (dict(phrase_version="old"), dict(pattern_version="old"),
                       dict(min_extended=7), dict(max_extended=51)):
            with self.subTest(change=change):
                self.reject_run(metadata=replace(self.s.metadata, **change))

    def test_passage_metadata(self):
        s = self.s.passages[0]
        with self.assertRaises(StatisticsConsistencyError):
            check_passage_statistics(self.p, replace(s, metadata=replace(s.metadata, max_extended=9)))

    def test_missing_occurrence(self):
        self.reject_index(positions={("blue", "sky"): (0,), ("green", "field"): (4,)})

    def test_duplicate_position(self):
        self.reject_index(positions={("blue", "sky"): (0, 0), ("green", "field"): (4,)})

    def test_position_crossing_punctuation(self):
        self.reject_index(positions={("blue", "sky"): (0, 2), ("sky", "green"): (3,)})

    def test_wrong_view_keys(self):
        self.reject_index(positions={("green", "field"): (0, 2), ("blue", "sky"): (4,)})

    def test_membership(self):
        self.reject_table(masks={("blue", "sky"): 7, ("green", "field"): 3})

    def test_coverage(self):
        for changes in (dict(shared=1), dict(universal=2), dict(exclusive=(0, 1, 0)),
                        dict(exclusive_repeated=(0, 1, 0))):
            self.reject_table(**changes)

    def test_pair_matrix(self):
        self.reject_table(pair_counts=((2, 0, 2), (1, 1, 1), (2, 1, 2)))

    def test_matrix_shape(self):
        self.reject_table(pair_counts=())

    def test_passage_order(self):
        d = self.s.discovery
        a, b, c = d.passages
        self.reject_run(discovery=replace(d, passages=(b, a, c)))

    def test_missing_view(self):
        d = self.s.discovery
        self.reject_run(discovery=replace(d, normalised=()))

    def test_wrong_index_source(self):
        self.reject_index(source=self.s.passages[1].discovery.source)

    def test_single_passage_diagnostics_do_not_reindex(self):
        with patch("analysis.ngram_statistics._index", side_effect=AssertionError("reindexed")), \
                patch("analysis.phrase_discovery._compare", side_effect=AssertionError("recompared")):
            check_run_statistics(self.submission, self.s)

    def test_independent_check_when_producer_loses_a_window(self):
        # Leave the faulty window producer in place while checking its output.
        with patch("analysis.ngrams.Source.windows", return_value=()):
            s = calculate_passage_statistics(self.p)
            with self.assertRaises(StatisticsConsistencyError):
                check_passage_statistics(self.p, s)

    def test_independent_check_when_producer_loses_a_pair(self):
        p = prepared("the quick brown fox jumps high")
        run = ProcessedRun((p, p), (), (), None)
        s = calculate_run_statistics(run)
        match, = s.discovery.extended
        broken = (replace(match, pairs=((0, 0),)),)
        d = replace(s.discovery, extended=broken)
        with patch("analysis.statistics_checks.extended_matches", return_value=broken), \
                self.assertRaisesRegex(StatisticsConsistencyError, "maximal pairs"):
            check_run_statistics(run, replace(s, discovery=d))

    def test_cap_continuation_independent(self):
        for size in (50, 51):
            p = prepared(" ".join(f"item{i}" for i in range(size)))
            run = ProcessedRun((p, p), (), (), None)
            s = calculate_run_statistics(run, check=True)
            match, = s.discovery.extended
            self.assertEqual(match.capped, size > 50)
            broken = (replace(match, capped_pairs=() if match.capped else ((0, 1),)),)
            with self.assertRaisesRegex(StatisticsConsistencyError, "truncation"):
                check_run_statistics(run, replace(s, discovery=replace(s.discovery, extended=broken)))

    def test_multiple_contexts(self):
        core = "the quick brown fox jumps high"
        p = prepared(*(f"{a} {core} {b}." for a, b in product(("go", "run"), ("up", "down"))))
        q = prepared("go " + core + " up.", core + ".")
        d = calculate_run_statistics(ProcessedRun((p, q), (), (), None), check=True).discovery
        m, = (m for m in d.extended if m.row.key == tuple(core.split()))
        self.assertEqual(m.pairs, ((0, 0), (0, 1), (1, 1)))

    def test_repetitive_sequences(self):
        rng = Random(504)
        for size in (7, 49, 50, 51, 72):
            a = prepared(" ".join(rng.choices(["go", "red"], k=size)))
            b = prepared("go " * size)
            run = ProcessedRun((a, b, a, b), (), (), None)
            s = calculate_run_statistics(run, check=True)
            self.assertIsNotNone(s.discovery.longest_shared(1, 3))
