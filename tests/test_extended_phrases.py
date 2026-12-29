"""Pair-specific maximal spans and a small independent exhaustive oracle."""

from collections import defaultdict
from dataclasses import replace
from itertools import combinations
from random import Random
from unittest import TestCase

from analysis.descriptive import calculate_run_statistics
from analysis.run import ProcessedRun
from analysis.statistics_consistency import StatisticsConsistencyError, check_run_statistics

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


CORE = "the quick brown fox jumps high"


def discover(*texts):
    return calculate_run_statistics(ProcessedRun(tuple(map(prepared, texts)), (), (), None)).discovery


def exhaustive(sequences):
    """Try every pair of starts on tiny single-segment inputs only."""
    expected = defaultdict(set)
    capped = defaultdict(set)
    starts = [(i, k) for i, seq in enumerate(sequences) for k in range(len(seq))]
    for (i, a), (j, b) in combinations(starts, 2):
        x, y = sequences[i], sequences[j]
        if a and b and x[a - 1] == y[b - 1]:
            continue
        n = 0
        while a + n < len(x) and b + n < len(y) and x[a + n] == y[b + n]:
            n += 1
        if n >= 6:
            key = x[a:a + min(n, 50)]
            expected[key].add((i, j))
            if n > 50:
                capped[key].add((i, j))
    return expected, capped


class TestExtendedPhrases(TestCase):
    def test_short(self):
        d = discover("the quick brown fox jumps", "the quick brown fox jumps")
        self.assertIsNone(d.longest_shared(0, 1))
        self.assertEqual(d.at(5).shared, 1)

    def test_six(self):
        m, = discover(CORE, CORE).extended
        self.assertEqual(m.row.key, tuple(CORE.split()))
        self.assertEqual(m.pairs, ((0, 1),))
        self.assertFalse(m.capped)

    def test_unshared(self):
        self.assertFalse(discover(CORE, "the quick brown fox jumps low").extended)

    def test_maximal_only(self):
        text = CORE + " above the trees"
        m, = discover(text, text).extended
        self.assertEqual(len(m.row.key), 9)

    def test_interior(self):
        a, b = "see " + CORE + " now", "watch " + CORE + " again"
        m, = discover(a, b).extended
        self.assertEqual(m.row.cells[0].spans[0].extract(a), CORE)
        self.assertEqual(m.row.cells[1].starts, (1,))

    def test_pair_specific(self):
        d = discover(CORE + " now", CORE + " now", CORE + " later")
        long, short = d.extended
        self.assertEqual(short.pairs, ((0, 2), (1, 2)))
        self.assertEqual(short.row.counts, (1, 1, 1))
        self.assertIs(d.longest_shared(1, 0), long)
        self.assertIs(d.longest_shared(0, 2), short)
        self.assertIsNone(d.longest_repeated(0))

    def test_local_repetition(self):
        d = discover(CORE + ". " + CORE, "another passage")
        m, = d.extended
        self.assertEqual(m.pairs, ((0, 0),))
        self.assertIs(d.longest_repeated(0), m)
        self.assertEqual(m.row.cells[0].starts, (0, 6))

    def test_overlapping_positions(self):
        d = discover("go " * 8)
        m = d.longest_repeated(0)
        assert m is not None
        self.assertEqual(len(m.row.key), 7)
        self.assertEqual(m.row.cells[0].starts, (0, 1))

    def test_barriers(self):
        self.assertEqual(discover(CORE, CORE.replace("fox", "fox,")).extended, ())

    def test_wording_only(self):
        self.assertEqual(discover(CORE + " colour", CORE + " color").extended[0].row.key,
                         tuple(CORE.split()))

    def test_exact_cap(self):
        text = " ".join("term" + str(i) for i in range(50))
        m, = discover(text, text).extended
        self.assertEqual(len(m.row.key), 50)
        self.assertFalse(m.capped)

    def test_truncation_per_pair(self):
        text = " ".join("term" + str(i) for i in range(50))
        m, = discover(text + " now", text + " now", text).extended
        self.assertTrue(m.capped)
        self.assertEqual(m.capped_pairs, ((0, 1),))
        self.assertEqual(len(m.row.key), 50)

    def test_invalid_positions(self):
        d = discover(CORE, CORE)
        with self.assertRaises(ValueError):
            d.longest_repeated(-1)
        with self.assertRaises(ValueError):
            d.longest_shared(1, 1)

    def test_missing_matches_detected(self):
        run = ProcessedRun((prepared(CORE), prepared(CORE)), (), (), None)
        s = calculate_run_statistics(run)
        with self.assertRaises(StatisticsConsistencyError):
            check_run_statistics(run, replace(s, discovery=replace(s.discovery, extended=())))

    def test_against_all_pairs(self):
        rng = Random(53)
        for length in (6, 15, 27, 52, 68):
            base = tuple(rng.choices(["go", "stop"], k=length))
            sequences = (base, base, ("try",) + base[1:], ("go",) * length)
            result = discover(*(" ".join(sequence) for sequence in sequences))
            pairs, caps = exhaustive(sequences)
            self.assertEqual({m.row.key: set(m.pairs) for m in result.extended}, pairs)
            self.assertEqual({m.row.key: set(m.capped_pairs) for m in result.extended if m.capped}, caps)
