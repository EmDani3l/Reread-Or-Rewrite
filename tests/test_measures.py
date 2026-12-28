"""Hand-calculated examples for Phase 4's shared statistical helpers."""

from dataclasses import FrozenInstanceError
from typing import Any, cast
from unittest import TestCase

from analysis.measures import distribution, format_metric, percentage, relative_frequency


class TestDistribution(TestCase):
    def test_order_and_repetitions(self):
        d = distribution([7, 1, 2, 1, 7])
        self.assertEqual(d.values, (7, 1, 2, 1, 7))
        self.assertEqual(d.frequencies, ((1, 2), (2, 1), (7, 2)))
        self.assertEqual(d.count, 5)

    def test_empty(self):
        d = distribution([])
        self.assertEqual(d.count, 0)
        self.assertEqual(d.frequencies, ())
        self.assertEqual((d.minimum, d.maximum, d.mean, d.median, d.standard_deviation),
                         (None,) * 5)

    def test_single(self):
        d = distribution([12])
        self.assertEqual(d.minimum, d.maximum)
        self.assertEqual(d.standard_deviation, 0)
        self.assertEqual(d.mean, 12)

    def test_zero_observations_are_values(self):
        d = distribution([0, 1, 0])
        self.assertEqual(d.minimum, 0)
        self.assertEqual(d.median, 0)
        self.assertEqual(d.frequencies, ((0, 2), (1, 1)))

    def test_even_median(self):
        d = distribution([1, 8, 3, 4])
        self.assertEqual((d.minimum, d.median, d.maximum, d.mean), (1, 3.5, 8, 4))

    def test_population_deviation(self):
        d = distribution([2, 4, 4, 4, 5, 5, 7, 9])
        self.assertEqual((d.mean, d.standard_deviation), (5, 2))

    def test_uniform(self):
        self.assertEqual(distribution([6, 6]).standard_deviation, 0)

    def test_generator(self):
        self.assertEqual(distribution(x for x in range(4)).values, (0, 1, 2, 3))

    def test_immutable_snapshot(self):
        values = [3, 1, 2]
        d = distribution(values)
        values.clear()
        self.assertEqual(d.values, (3, 1, 2))
        with self.assertRaises(FrozenInstanceError):
            setattr(d, "mean", 0)

    def test_negative_length(self):
        with self.assertRaises(ValueError):
            distribution([1, -1])


class TestRates(TestCase):
    def test_original_comma_example(self):
        for count, words in ((4, 50), (8, 100)):
            self.assertEqual(relative_frequency(count, words), count)
            self.assertEqual(relative_frequency(count, words, 10), 0.8)
            self.assertEqual(relative_frequency(count, words, 25), 2)

    def test_zero_occurrences(self):
        self.assertEqual(relative_frequency(0, 40, 10), 0)
        self.assertEqual(percentage(0, 40), 0)

    def test_zero_denominator(self):
        self.assertIsNone(relative_frequency(0, 0, 10))
        self.assertIsNone(relative_frequency(3, 0, 25))
        self.assertIsNone(percentage(0, 0))

    def test_raw_without_denominator(self):
        self.assertEqual(relative_frequency(3, 0, "raw"), 3)

    def test_many_marks_per_word(self):
        self.assertEqual(relative_frequency(3, 1, 10), 30)

    def test_percentages(self):
        self.assertEqual(percentage(3, 4), 75)
        self.assertEqual(percentage(7, 7), 100)
        self.assertAlmostEqual(percentage(1, 3) or 0, 100 / 3)

    def test_invalid_share(self):
        with self.assertRaises(ValueError):
            percentage(5, 4)

    def test_invalid_counts(self):
        with self.assertRaises(ValueError):
            relative_frequency(-1, 10)
        with self.assertRaises(ValueError):
            percentage(1, -1)
        with self.assertRaises(TypeError):
            relative_frequency(True, 5)

    def test_invalid_unit(self):
        with self.assertRaises(ValueError):
            relative_frequency(3, 5, cast(Any, 100))

    def test_display_precision(self):
        value = relative_frequency(1, 3, 10)
        self.assertEqual(value, 10 / 3)
        self.assertEqual(format_metric(value), "3.33")
        self.assertEqual(format_metric(2), "2")
        self.assertEqual(format_metric(2.0), "2.00")
        self.assertEqual(format_metric(percentage(2, 3), percent=True), "66.67%")

    def test_unavailable_display(self):
        self.assertEqual(format_metric(None), "N/A")
        self.assertEqual(format_metric(None, percent=True), "N/A")
