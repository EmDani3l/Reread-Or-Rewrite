"""Phase 3.5D integration tests for mixed numerical ranges."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from analysis.mixed_numbers import find_mixed_numbers
from analysis.mixed_ranges import (
    exclude_mixed_range_overlaps,
    find_mixed_ranges,
)
from analysis.numbers import (
    find_digit_expressions,
    find_spelled_out_expressions,
)
from analysis.passage import TextSpan
from analysis.ranges import find_ranges
from analysis.special_numbers import (
    find_dates,
    find_fractions_and_ratios,
    find_times,
)


class TestMixedRangeIntegration(TestCase):
    def test_references(self):
        text = (
            "Visit https://example.com/2-5-million "
            "or a2-5@example.org. Cost 3–6 million."
        )

        hits = find_mixed_ranges(text)

        self.assertEqual(
            [r.span.extract(text) for r in hits],
            ["3–6 million"],
        )

    def test_special_formats(self):
        text = (
            "On 12/05/2025 at 10:30 AM, "
            "the ratio was 16:9. Share 3/4. "
            "Cost 2–5 million."
        )

        hits = find_mixed_ranges(text)

        self.assertEqual(
            [r.span.extract(text) for r in hits],
            ["2–5 million"],
        )

    def test_each_protection_source(self):
        text = "2 to 5 million"

        marker = SimpleNamespace(
            span=TextSpan(2, 4),
        )

        for name in (
            "find_dates",
            "find_times",
            "find_fractions_and_ratios",
        ):
            with self.subTest(name=name):
                with patch(
                    "analysis.mixed_ranges." + name,
                    return_value=(marker,),
                ):
                    self.assertEqual(
                        find_mixed_ranges(text),
                        (),
                    )

    def test_caller_exclusions(self):
        text = "2–5 million and 6–8 million."

        for start in (0, 1, 2, 7):
            with self.subTest(start=start):
                hits = find_mixed_ranges(
                    text,
                    excluded_spans=(
                        TextSpan(start, start + 1),
                    ),
                )

                self.assertEqual(
                    [r.span.extract(text) for r in hits],
                    ["6–8 million"],
                )

    def test_nested_exclusions(self):
        text = "Cost 2–5 million."

        spans = (
            TextSpan(1, 2),
            TextSpan(0, len(text)),
        )

        self.assertEqual(
            find_mixed_ranges(text, excluded_spans=spans),
            (),
        )

    def test_touching_spans(self):
        text = "(2–5 million)"

        spans = (
            TextSpan(0, 1),
            TextSpan(len(text) - 1, len(text)),
        )

        self.assertEqual(
            len(find_mixed_ranges(text, excluded_spans=spans)),
            1,
        )

    def test_digits(self):
        text = "In 2025, revenue rose from 2 to 5 million."

        keep = exclude_mixed_range_overlaps(
            find_digit_expressions(text),
            find_mixed_ranges(text),
        )

        self.assertEqual(
            [n.span.extract(text) for n in keep],
            ["2025"],
        )

    def test_cardinals(self):
        text = "Seven teams raised two million to 5 million."

        keep = exclude_mixed_range_overlaps(
            find_spelled_out_expressions(text),
            find_mixed_ranges(text),
        )

        self.assertEqual(
            [n.span.extract(text) for n in keep],
            ["Seven"],
        )

    def test_ordinary_range(self):
        text = "7 to 9 days. Then 2 to 5 million."

        keep = exclude_mixed_range_overlaps(
            find_ranges(text),
            find_mixed_ranges(text),
        )

        self.assertEqual(
            [n.span.extract(text) for n in keep],
            ["7 to 9"],
        )

    def test_ambiguous_range_suppresses_digits(self):
        text = "500 to 2 million, then 7."

        hits = find_mixed_ranges(text)

        self.assertEqual(len(hits), 1)

        keep = exclude_mixed_range_overlaps(
            find_digit_expressions(text),
            hits,
        )

        self.assertEqual(
            [n.span.extract(text) for n in keep],
            ["7"],
        )

    def test_full_span_and_word_exclusions(self):
        text = "Between 2 million and 5 million"

        item, = find_mixed_ranges(text)

        self.assertEqual(
            item.span.extract(text),
            text,
        )

        self.assertEqual(
            [
                span.extract(text)
                for span in item.excluded_spans
            ],
            ["2 million", "5 million"],
        )

    def test_mixed_numbers(self):
        text = "2 million to 5 million. Separately, 1.5 million."

        keep = exclude_mixed_range_overlaps(
            find_mixed_numbers(text),
            find_mixed_ranges(text),
        )

        self.assertEqual(
            [n.span.extract(text) for n in keep],
            ["1.5 million"],
        )

    def test_report(self):
        text = (
            "On 12/05/2025 at 10:30 AM, revenue was "
            "between $2 million and $5 million. "
            "Expenditure was $1.5 million. "
            "Staff rose from 500 to 800 thousand. "
            "The ratio was 3:4."
        )

        hits = find_mixed_ranges(text)

        # Collect higher-priority special numerical expressions.
        protected = (
            *find_dates(text),
            *find_times(text),
        )

        fractions = exclude_mixed_range_overlaps(
            find_fractions_and_ratios(text),
            protected,
        )

        spans = [
            item.span
            for item in (*protected, *fractions, *hits)
        ]

        # Scan for independent mixed numerical expressions.
        mixed = find_mixed_numbers(
            text,
            excluded_spans=tuple(
                sorted(spans, key=lambda s: s.start)
            ),
        )

        spans.extend(item.span for item in mixed)

        self.assertEqual(
            [
                span.extract(text)
                for span in sorted(spans, key=lambda s: s.start)
            ],
            [
                "12/05/2025",
                "10:30 AM",
                "between $2 million and $5 million",
                "$1.5 million",
                "from 500 to 800 thousand",
                "3:4",
            ],
        )