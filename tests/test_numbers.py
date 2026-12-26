"""Tests for digit expressions and English cardinal number components."""

from unittest import TestCase

from analysis.numbers import (
    _NumberPart,
    _classify_number_part,
    find_digit_expressions
)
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


class TestNumberParts(TestCase):
    UNITS = "one two three four five six seven eight nine".split()
    TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()

    def test_zero_and_units(self):
        self.assertEqual(_classify_number_part("zero"), _NumberPart("zero", 0))
        for value, word in enumerate(self.UNITS, start=1):
            self.assertEqual(_classify_number_part(word), _NumberPart("unit", value))

    def test_ten_to_nineteen(self):
        words = (
            "ten eleven twelve thirteen fourteen fifteen "
            "sixteen seventeen eighteen nineteen"
        ).split()
        for value, word in enumerate(words, start=10):
            self.assertEqual(_classify_number_part(word), _NumberPart("teen", value))

    def test_tens(self):
        for digit, word in enumerate(self.TENS, start=2):
            self.assertEqual(_classify_number_part(word), _NumberPart("tens", digit * 10))

    def test_hundred_and_scales(self):
        self.assertEqual(_classify_number_part("hundred"), _NumberPart("hundred", 100))
        for word, value in [
            ("thousand", 1_000),
            ("million", 1_000_000),
            ("billion", 1_000_000_000),
        ]:
            self.assertEqual(_classify_number_part(word), _NumberPart("scale", value))

    def test_all_hyphenated_cardinals(self):
        for tens, left in enumerate(self.TENS, start=2):
            for unit, right in enumerate(self.UNITS, start=1):
                word = f"{left}-{right}"
                with self.subTest(word=word):
                    expected = _NumberPart("compound", tens * 10 + unit)
                    self.assertEqual(_classify_number_part(word), expected)

    def test_case_and_hyphen_variants(self):
        for word in ("FORTY-THREE", "Forty\u2010three", "fOrTy\u2011ThReE"):
            self.assertEqual(_classify_number_part(word), _NumberPart("compound", 43))

    def test_article_and_connector_have_no_value(self):
        self.assertEqual(_classify_number_part("A"), _NumberPart("article", None))
        self.assertEqual(_classify_number_part("and"), _NumberPart("connector", None))

    def test_rejected_words_and_compounds(self):
        for word in (
            "apple", "dozen", "nil", "nought", "hundreds", "trillion",
            "fourty", "ninty", "first", "twenty-first", "43", "forty three",
            "twenty-zero", "twenty-ten", "five-six", "three-hundred",
            "forty-three-year-old", "twenty--one", "one-two-three",
        ):
            with self.subTest(word=word):
                self.assertIsNone(_classify_number_part(word))