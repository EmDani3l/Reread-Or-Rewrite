"""Phase 3.5.3.5.6.5.5 — Mixed number integration and regression tests."""

from decimal import Decimal
from unittest import TestCase

from analysis.mixed_numbers import (
    exclude_mixed_overlaps,
    find_mixed_numbers,
)
from analysis.numbers import (
    find_digit_expressions,
    find_spelled_out_expressions,
)
from analysis.passage import TextSpan
from analysis.ranges import find_ranges
from analysis.references import find_references
from analysis.special_numbers import (
    find_dates,
    find_fractions_and_ratios,
    find_times,
)
from analysis.words import extract_word_spans


REPORT = (
    "In 2025, the organisation raised S$2 million five hundred thousand "
    "from 3,500 donors. By 15 December 2026, another 1.5 million had "
    "been pledged. Approximately 25% of the funding was allocated to "
    "three thousand 500 students across 10–15 programmes."
)


class TestMixedNumberIntegration(TestCase):
    def test_funding_report(self):
        numbers = find_mixed_numbers(REPORT)

        self.assertEqual(
            [(n.span.extract(REPORT), n.value) for n in numbers],
            [
                (
                    "S$2 million five hundred thousand",
                    Decimal("2500000"),
                ),
                (
                    "1.5 million",
                    Decimal("1500000"),
                ),
                (
                    "three thousand 500",
                    Decimal("3500"),
                ),
            ],
        )

        self.assertEqual(numbers[0].currency, "S$")
        self.assertTrue(numbers[1].has_decimal)
        self.assertEqual(
            numbers[2].coefficient_forms,
            ("spelled_out", "digits"),
        )

    def test_special_recognisers_supply_exclusions(self):
        text = (
            "On 25/12/2026 at 10:30, the fund reached 2 million. "
            "It covered 1/2 of the costs for 10–15 projects. "
            "A further 500 thousand was approved."
        )

        spans: list[TextSpan] = []

        for recognise, expected in (
            (find_dates, "25/12/2026"),
            (find_times, "10:30"),
            (find_fractions_and_ratios, "1/2"),
            (find_ranges, "10–15"),
        ):
            with self.subTest(expected=expected):
                matches = recognise(text)

                self.assertIn(
                    expected,
                    [m.span.extract(text) for m in matches],
                )

                spans.extend(m.span for m in matches)

        numbers = find_mixed_numbers(
            text,
            excluded_spans=tuple(spans),
        )

        self.assertEqual(
            [n.span.extract(text) for n in numbers],
            ["2 million", "500 thousand"],
        )

    def test_reference_protection_with_reused_words(self):
        text = (
            "Visit https://example.org/2 million or email "
            "3 thousand@example.org. "
            "The confirmed total was 4 million."
        )

        refs = find_references(text)

        self.assertEqual(
            (len(refs.urls), len(refs.emails)),
            (1, 1),
        )

        words = extract_word_spans(text, refs)

        number, = find_mixed_numbers(text, words)

        self.assertEqual(number.span.extract(text), "4 million")
        self.assertEqual(
            number.span.start,
            text.index("4 million"),
        )

    def test_filter_actual_digit_and_cardinal_matches(self):
        text = (
            "We counted 3 million five thousand and 20 items. "
            "Add 3 boxes and five bags."
        )

        mixed = find_mixed_numbers(text)
        digits = find_digit_expressions(text)
        cardinals = find_spelled_out_expressions(text)

        self.assertEqual(
            [n.value for n in mixed],
            [Decimal("3005020")],
        )

        self.assertIn(
            "20",
            [n.span.extract(text) for n in digits],
        )

        self.assertIn(
            "five thousand",
            [n.span.extract(text) for n in cardinals],
        )

        kept = exclude_mixed_overlaps(
            digits + cardinals,
            mixed,
        )

        self.assertEqual(
            [(n.span.extract(text), n.span.start) for n in kept],
            [
                ("3", text.rindex("3")),
                ("five", text.rindex("five")),
            ],
        )

    def test_reusing_words_preserves_all_components(self):
        words = extract_word_spans(REPORT)

        automatic = find_mixed_numbers(REPORT)
        reused = find_mixed_numbers(REPORT, words)

        self.assertEqual(len(automatic), 3)
        self.assertEqual(automatic, reused)

        for left, right in zip(automatic, reused):
            self.assertEqual(
                left.components,
                right.components,
            )

            self.assertEqual(
                left.separators(REPORT),
                right.separators(REPORT),
            )

    def test_signed_currency_round_trip(self):
        raw = "-S$3 MILLION\tTwenty-Five Thousand  AND 60"
        text = f"The revised balance was {raw} after adjustments."

        number, = find_mixed_numbers(text)

        self.assertEqual(number.value, Decimal("-3025060"))
        self.assertEqual(number.as_expression().kind, "currency")
        self.assertEqual(number.components[0].sign, "-")
        self.assertEqual(number.form_changes, 2)

        parts = number.component_texts(text)
        gaps = number.separators(text)

        self.assertEqual(len(gaps), len(parts) - 1)

        rebuilt = parts[0] + "".join(
            gap + part
            for gap, part in zip(gaps, parts[1:])
        )

        self.assertEqual(rebuilt, raw)
        self.assertEqual(number.span.extract(text), raw)

    def test_offsets_after_unicode_and_line_breaks(self):
        text = "Café — 📊\r\n2 million records.\n\nThree thousand 500 entries."

        numbers = find_mixed_numbers(text)

        expected = (
            "2 million",
            "Three thousand 500",
        )

        self.assertEqual(len(numbers), len(expected))

        for number, raw in zip(numbers, expected):
            start = text.index(raw)

            self.assertEqual(
                number.span,
                TextSpan(start, start + len(raw)),
            )

            self.assertEqual(
                number.as_expression().span,
                number.span,
            )

    def test_protected_range_between_repeated_amounts(self):
        raw = "between 2 million and 5 million"

        text = (
            f"3 million initially, {raw} later, "
            "and 3 million today."
        )

        start = text.index(raw)
        blocked = TextSpan(start, start + len(raw))

        self.assertEqual(len(find_mixed_numbers(text)), 4)

        numbers = find_mixed_numbers(
            text,
            excluded_spans=(blocked,),
        )

        self.assertEqual(
            [n.span.start for n in numbers],
            [0, text.rindex("3 million")],
        )

    def test_resume_after_ambiguous_context(self):
        text = (
            "The estimate was 1/2 million. "
            "No one expected a million 500 thousand."
        )

        number, = find_mixed_numbers(text)

        self.assertEqual(
            number.span.extract(text),
            "a million 500 thousand",
        )

        self.assertEqual(number.value, Decimal("1500000"))

    def test_same_value_different_writing_styles(self):
        text = (
            "3 million five thousand and 20 versus "
            "three million 5 thousand and 20."
        )

        first, second = find_mixed_numbers(text)

        self.assertEqual(first.value, second.value)

        self.assertEqual(
            (first.form_changes, second.form_changes),
            (2, 1),
        )

        self.assertLessEqual(
            first.span.end,
            second.span.start,
        )

    def test_no_mixed_numbers_keeps_ordinary_matches(self):
        text = "We counted 25 adults and six children."

        ordinary = (
            find_digit_expressions(text)
            + find_spelled_out_expressions(text)
        )

        mixed = find_mixed_numbers(text)

        self.assertTrue(ordinary)
        self.assertEqual(mixed, ())

        self.assertEqual(
            exclude_mixed_overlaps(ordinary, mixed),
            ordinary,
        )

    def test_repeated_paragraphs_keep_distinct_offsets(self):
        paragraph = (
            "We recorded 2.50 million visits "
            "and three thousand 500 sales.\n"
        )

        text = paragraph * 50

        numbers = find_mixed_numbers(text)

        self.assertEqual(len(numbers), 100)

        for i in range(50):
            for j, raw in enumerate(
                ("2.50 million", "three thousand 500")
            ):
                number = numbers[2 * i + j]

                start = (
                    i * len(paragraph)
                    + paragraph.index(raw)
                )

                self.assertEqual(number.span.start, start)
                self.assertEqual(number.span.extract(text), raw)