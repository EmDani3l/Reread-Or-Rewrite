"""Frequency evidence, including rate denominators, deterministic pages and filters."""

from dataclasses import FrozenInstanceError
from string import ascii_lowercase
from typing import Any
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.similarity_evidence import ComparisonInputs, term_evidence
from analysis.vocabulary_similarity import compare_vocabulary

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def view(a, b, *, content=False):
    x, y = (ComparisonInputs.build(calculate_passage_statistics(p)) for p in (a, b))
    return compare_vocabulary(x.content, y.content) if content else compare_vocabulary(x.wording, y.wording)


class TestFrequencyComparison(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = view(prepared("Red red blue green"), prepared("red blue"))

    def terms(self, **options):
        return [r.term for r in self.v.frequencies(FrequencyQuery(**options))]

    def test_default_page(self):
        self.assertEqual([r.term for r in self.v.frequencies()], ["blue", "green", "red"])
        self.assertEqual(self.v.frequencies(), self.v.frequencies(FrequencyQuery()))

    def test_default_page_size(self):
        v = view(prepared(" ".join("word" + c for c in ascii_lowercase)), prepared("extra"))
        self.assertEqual(len(v.frequencies()), 25)
        self.assertEqual(len(v.frequencies(FrequencyQuery(offset=25))), 2)

    def test_explicit_units(self):
        row = self.v.term("blue")
        self.assertEqual(row.values(), (1, 1))
        self.assertEqual(row.values(10), (2.5, 5))
        self.assertEqual(row.values(25), (6.25, 12.5))
        self.assertEqual(row.difference("raw"), 0)
        self.assertEqual(row.difference(10), 2.5)
        self.assertEqual(row.difference(), 6.25)

    def test_proportional_rates(self):
        row = self.v.term("red")
        self.assertEqual((row.difference("raw"), row.difference(25)), (-1, 0))
        self.assertEqual(self.terms(direction="equal"), ["red"])
        self.assertEqual(self.terms(direction="equal", unit="raw"), ["blue"])

    def test_exclusive_difference(self):
        row = self.v.term("green")
        self.assertEqual((row.difference(), row.absolute_difference()), (-6.25, 6.25))
        self.assertEqual(row.second.spans, ())
        self.assertEqual(self.v.reversed().term("green").difference(), 6.25)

    def test_unit_dependent_direction(self):
        self.assertEqual(self.terms(direction="first"), ["green"])
        self.assertEqual(self.terms(direction="second"), ["blue"])
        self.assertEqual(self.terms(direction="first", unit="raw"), ["green", "red"])
        self.assertEqual(self.terms(direction="second", unit="raw"), [])

    def test_groups(self):
        self.assertEqual(self.terms(group="shared"), ["blue", "red"])
        self.assertEqual(self.terms(group="first_only"), ["green"])
        self.assertEqual(self.terms(group="second_only"), [])
        v = self.v.reversed()
        self.assertEqual(v.frequencies(FrequencyQuery(group="second_only")), v.evidence("second_only"))

    def test_order(self):
        for sort, expected in (
            ("first", "red blue green"), ("second", "blue red green"),
            ("combined", "red blue green"), ("alphabetical", "blue green red"),
            ("difference_asc", "green red blue"), ("difference_desc", "blue red green"),
            ("absolute", "blue green red"), ("smallest", "red blue green"),
            ("contribution", "red blue green"),
        ):
            with self.subTest(sort=sort):
                self.assertEqual(self.terms(sort=sort), expected.split())

    def test_product_order_differs_from_combined(self):
        v = view(prepared("cat cat cat cat cat dog dog dog"), prepared("cat dog dog"))
        self.assertEqual(v.frequencies(FrequencyQuery(sort="combined"))[0].term, "cat")
        self.assertEqual(v.frequencies(FrequencyQuery(sort="contribution"))[0].term, "dog")

    def test_minimum_combined(self):
        self.assertEqual(self.terms(min_combined=2), ["blue", "red"])
        self.assertEqual(self.terms(min_combined=3), ["red"])
        self.assertEqual(self.terms(min_combined=4), [])

    def test_minimum_difference(self):
        self.assertEqual(self.terms(min_difference=6.25), ["blue", "green"])
        self.assertEqual(self.terms(min_difference=6.25, unit=10), [])
        self.assertEqual(self.terms(min_difference=1, unit="raw"), ["green", "red"])

    def test_minimum_contribution_points(self):
        self.assertEqual(self.terms(min_contribution=0), self.terms())
        self.assertEqual(self.terms(min_contribution=30), ["red"])
        self.assertEqual(self.terms(min_contribution=60), [])
        self.assertEqual(self.terms(min_contribution=100 / (12 ** 0.5)), ["blue", "red"])

    def test_combined_filters(self):
        self.assertEqual(self.terms(group="shared", min_combined=2, min_difference=1,
                                    direction="second", min_contribution=20), ["blue"])

    def test_paginate_after_filtering(self):
        self.assertEqual(self.terms(group="shared", limit=1) + self.terms(group="shared", offset=1),
                         self.terms(group="shared"))
        self.assertEqual(self.terms(group="shared", offset=2), [])
        self.assertEqual(self.terms(offset=100), [])

    def test_per_page_evidence_only(self):
        with patch("analysis.frequency_comparison.term_evidence", wraps=term_evidence) as make:
            self.v.frequencies(FrequencyQuery(offset=1, limit=1))
        self.assertEqual(make.call_count, 1)

    def test_same_evidence_across_methods(self):
        for row in self.v.frequencies():
            self.assertEqual(row, self.v.term(row.term))
        self.assertEqual(self.v.evidence(), self.v.frequencies(FrequencyQuery(group="shared",
                                                                             sort="combined")))

    def test_source_preserved(self):
        row = self.v.frequencies(FrequencyQuery(sort="contribution"))[0]
        self.assertEqual([s.extract("Red red blue green") for s in row.first.spans], ["Red", "red"])
        self.assertEqual(dict(row.first.original_forms), {"Red": 1, "red": 1})
        self.assertEqual(row.first.word_indices, (0, 1))

    def test_content_denominator(self):
        v = view(prepared("red-red"), prepared("the red"), content=True)
        row, = v.frequencies()
        self.assertEqual(row.first.word_indices, (0, 0))
        self.assertEqual(row.values(25), (50, 12.5))
        self.assertEqual(row.difference(), -37.5)
        self.assertEqual(row.contribution_points, 100)

    def test_excluded_number_still_counts_towards_length(self):
        v = view(prepared("43", numbers=("43",)), prepared("red blue"))
        self.assertEqual(v.term("blue").difference(10), 5)
        self.assertEqual(len(v.frequencies(FrequencyQuery(direction="second"))), 2)
        self.assertEqual(v.frequencies(FrequencyQuery(min_contribution=0)), ())

    def test_no_written_words(self):
        v = view(prepared(""), prepared("red blue"))
        row = v.term("blue")
        self.assertIsNone(row.difference(10))
        self.assertIsNone(row.absolute_difference())
        self.assertEqual(row.difference("raw"), 1)
        self.assertEqual(len(v.frequencies()), 2)
        self.assertEqual(v.frequencies(FrequencyQuery(direction="equal")), ())
        self.assertEqual(v.frequencies(FrequencyQuery(min_difference=0)), ())
        self.assertEqual(len(v.frequencies(FrequencyQuery(direction="second", unit="raw"))), 2)

    def test_reverse(self):
        for row in self.v.frequencies():
            back = self.v.reversed().term(row.term)
            self.assertEqual(back.values(), row.values()[::-1])
            self.assertEqual(back.contribution, row.contribution)
            delta = row.difference()
            assert delta is not None
            self.assertEqual(back.difference(), -delta)

    def test_invalid_options(self):
        options: dict[str, tuple[Any, ...]] = {
            "unit": (True, 25.0, "25", 100), "sort": ("largest", None),
            "group": ("exclusive", 0), "direction": ("higher", False),
            "min_combined": (True, 0, 0.5), "offset": (-1, 1.5, False), "limit": (0, True, 2.5),
            "min_difference": (-1, False, float("nan"), float("inf"), "0"),
            "min_contribution": (-1, 101, True, float("nan"), float("inf")),
        }
        for name, invalid in options.items():
            for value in invalid:
                with self.subTest(option=name, value=value), self.assertRaises(ValueError):
                    FrequencyQuery(**{name: value})

    def test_invalid_row_unit(self):
        bad: Any = 25.0
        with self.assertRaises(ValueError):
            self.v.term("blue").difference(bad)

    def test_immutable_query(self):
        with self.assertRaises(FrozenInstanceError):
            setattr(FrequencyQuery(), "unit", 10)
