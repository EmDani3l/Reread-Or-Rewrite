"""Window examples, boundary conditions and a deterministic reference calculation."""

from random import Random
from statistics import fmean
from typing import Any, cast
from unittest import TestCase

from analysis.lexical_diversity import calculate_mattr


class TestMATTR(TestCase):
    def test_worked_example(self):
        result = calculate_mattr("the cat saw the dog chase the bird".split(), 5)
        self.assertEqual(result.values, (80, 100, 80, 80))
        self.assertEqual((result.mean, result.minimum, result.maximum), (85, 80, 100))

    def test_empty(self):
        result = calculate_mattr([])
        self.assertEqual(result.window_size, 25)
        self.assertEqual(result.window_count, 0)
        self.assertEqual(result.values, ())
        self.assertEqual((result.mean, result.minimum, result.maximum), (None, None, None))

    def test_short_view(self):
        result = calculate_mattr(["word"] * 24)
        self.assertEqual(result.window_count, 0)
        self.assertIsNone(result.mean)

    def test_exact_window(self):
        result = calculate_mattr(["a"] * 23 + ["b", "c"])
        self.assertEqual(result.values, (12,))
        self.assertEqual(result.mean, 12)

    def test_window_counts(self):
        for n, expected in ((10, 0), (24, 0), (25, 1), (26, 2), (100, 76), (1000, 976)):
            self.assertEqual(calculate_mattr(["x"] * n).window_count, expected)

    def test_one_term_windows(self):
        self.assertEqual(calculate_mattr(["a", "a", "b"], 1).values, (100, 100, 100))

    def test_all_distinct(self):
        self.assertEqual(calculate_mattr([str(n) for n in range(100)]).mean, 100)

    def test_all_identical(self):
        result = calculate_mattr(["cat"] * 40)
        self.assertEqual((result.minimum, result.maximum, result.mean), (4, 4, 4))

    def test_outgoing_still_in_window(self):
        result = calculate_mattr(["a", "a", "b", "c"], 3)
        self.assertEqual(result.values, (200 / 3, 100))

    def test_last_occurrence_removed(self):
        self.assertEqual(calculate_mattr(["a", "b", "b"], 2).values, (100, 50))

    def test_outgoing_equals_incoming(self):
        self.assertEqual(calculate_mattr(["a", "b", "a", "b"], 2).values, (100, 100, 100))

    def test_no_early_rounding(self):
        result = calculate_mattr(["a", "a", "b"], 3)
        self.assertEqual(result.mean, 200 / 3)

    def test_invalid_window_sizes_even_if_empty(self):
        for size in (0, -2, 2.5, True, "25", None):
            with self.subTest(size=size), self.assertRaises(ValueError):
                calculate_mattr([], cast(Any, size))

    def test_reject_raw_text(self):
        with self.assertRaises(TypeError):
            calculate_mattr("one two three", 2)

    def test_source_unchanged(self):
        terms = ["a", "b", "a"]
        calculate_mattr(terms, 2)
        self.assertEqual(terms, ["a", "b", "a"])

    def test_against_direct_window_counts(self):
        random = Random(401)
        for _ in range(200):
            size = random.randint(1, 32)
            terms = random.choices("abcdefghi", k=random.randint(0, 100))
            expected = tuple(
                len(set(terms[i:i + size])) * 100 / size
                for i in range(len(terms) - size + 1)
            )
            result = calculate_mattr(terms, size)
            self.assertEqual(result.values, expected)
            self.assertEqual(result.mean, fmean(expected) if expected else None)
            self.assertEqual(result.minimum, min(expected, default=None))
            self.assertEqual(result.maximum, max(expected, default=None))
