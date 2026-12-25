"""Digit recognition and classification for Phase 3.5.3.2."""

from unittest import TestCase

from analysis.numbers import find_digit_expressions
from analysis.passage import NumberExpression, TextSpan


class TestDigitExpressions(TestCase):
    def check_kind(self, kind: str, examples: list[str]) -> None:
        for text in examples:
            with self.subTest(text=text):
                numbers = find_digit_expressions(text)
                self.assertEqual(len(numbers), 1)
                self.assertEqual(numbers[0].form, "digits")
                self.assertEqual(numbers[0].kind, kind)
                self.assertEqual(numbers[0].span.extract(text), text)

    def test_integers(self):
        self.check_kind("integer", ["0", "43", "+43", "-43", "2026", "1,000,000"])

    def test_decimals(self):
        self.check_kind("decimal", ["3.14", "-0.25", "1,234.56"])

    def test_percentages(self):
        self.check_kind("percentage", ["25%", "99.9%", "-0.5%"])

    def test_currencies(self):
        self.check_kind("currency", ["$100", "£50", "€20", "¥10", "S$50", "-S$1,234.50"])

    def test_invalid_formats_are_not_counted_in_pieces(self):
        for text in ("$50%", "S$50%", "1,23", "1.2.3", ".5"):
            with self.subTest(text=text):
                self.assertEqual(find_digit_expressions(text), ())

    def test_non_numeric_words(self):
        text = "CS4225 COVID-19 3D 21st 20-year-old 5kg 1.5kg 5%off O(n²) forty-three"
        self.assertEqual(find_digit_expressions(text), ())

    def test_references_and_keycaps(self):
        text = "Email 43@example.com or visit https://example.org/25. 1️⃣"
        self.assertEqual(find_digit_expressions(text), ())

    def test_repeated_numbers_and_original_positions(self):
        text = "43, 43 and S$5."
        self.assertEqual(
            find_digit_expressions(text),
            (
                NumberExpression(TextSpan(0, 2), "digits", kind="integer"),
                NumberExpression(TextSpan(4, 6), "digits", kind="integer"),
                NumberExpression(TextSpan(11, 14), "digits", kind="currency"),
            ),
        )