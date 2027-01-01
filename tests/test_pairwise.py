"""Pair generation, order, validation and score invariants."""

from dataclasses import FrozenInstanceError
from typing import Any
from unittest import TestCase

from analysis.pairwise import PassagePair, passage_pairs
from analysis.similarity_scores import SimilarityScore


class TestPairs(TestCase):
    def test_counts(self):
        for n, total in enumerate((1, 3, 6, 10, 15), 2):
            with self.subTest(n=n):
                self.assertEqual(len(passage_pairs(n)), total)
                self.assertEqual(len(set(passage_pairs(n))), total)

    def test_order(self):
        pairs = passage_pairs(4)
        self.assertEqual([(p.first, p.second) for p in pairs],
                         [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])

    def test_no_reverse_or_self_pairs(self):
        for pair in passage_pairs(6):
            self.assertLess(pair.first, pair.second)
            self.assertNotIn(pair.reversed(), passage_pairs(6))

    def test_reverse(self):
        p = PassagePair(2, 0)
        self.assertEqual(p.reversed(), PassagePair(0, 2))
        self.assertEqual(p.reversed().reversed(), p)

    def test_invalid_sizes(self):
        sizes: tuple[Any, ...] = (0, 1, 7, -2, 3.0, True, None)
        for n in sizes:
            with self.assertRaises(ValueError):
                passage_pairs(n)

    def test_invalid_positions(self):
        cases: tuple[Any, ...] = ((-1, 0), (1, 1), (2, -1), (0, False), (1.0, 0))
        for args in cases:
            with self.assertRaises(ValueError):
                PassagePair(*args)

    def test_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            setattr(PassagePair(0, 1), "first", 1)


class TestScores(TestCase):
    def test_zero_is_available(self):
        zero = SimilarityScore(0.0)
        self.assertTrue(zero.available)
        self.assertEqual(zero.percentage, 0)

    def test_unrounded(self):
        s = SimilarityScore(1 / 3)
        self.assertEqual(s.value, 1 / 3)
        self.assertAlmostEqual(s.percentage or 0, 100 / 3)
        self.assertNotEqual(s.percentage, 33.33)

    def test_missing(self):
        s = SimilarityScore(None, "no_vocabulary_both")
        self.assertIsNone(s.percentage)
        self.assertFalse(s.available)
        self.assertEqual(s.reversed(), s)

    def test_reverse_reason(self):
        s = SimilarityScore(None, "no_vocabulary_first")
        self.assertEqual(s.reversed().reason, "no_vocabulary_second")
        self.assertEqual(s.reversed().reversed(), s)

    def test_invalid_fractions(self):
        for value in (-0.1, 1.1, True, float("inf"), float("-inf"), float("nan")):
            with self.assertRaises(ValueError):
                SimilarityScore(value)

    def test_invalid_reason(self):
        with self.assertRaises(ValueError):
            SimilarityScore(None)
        with self.assertRaises(ValueError):
            SimilarityScore(0.0, "no_vocabulary_first")
        invalid: Any = "unknown"
        with self.assertRaises(ValueError):
            SimilarityScore(None, invalid)
