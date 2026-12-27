"""Phase 3.5.3.5.6.1 tests using hand-labelled numerical expressions."""

from decimal import Decimal
from typing import get_args, get_type_hints
from unittest import TestCase

from analysis.mixed_numbers import (
    MixedNumber,
    NumberComponent,
    scale_multiplier,
)
from analysis.passage import NumberExpression, TextSpan


class TestNumberComponent(TestCase):

    def test_supported_scales(self):
        self.assertEqual(scale_multiplier("hundred"), 100)
        self.assertEqual(scale_multiplier("Thousand"), 1_000)
        self.assertEqual(scale_multiplier("MILLION"), 1_000_000)
        self.assertEqual(scale_multiplier("billion"), 1_000_000_000)

    def test_unsupported_scales(self):
        for word in (
            "millions",
            "trillion",
            "k",
            "M",
            "million-dollar",
            "percent",
        ):
            with self.subTest(word=word):
                self.assertIsNone(scale_multiplier(word))

    def test_scaled_decimal(self):
        part = NumberComponent(
            TextSpan(0, 11),
            Decimal("1.5"),
            1_000_000,
        )

        self.assertEqual(part.value, Decimal("1500000"))

    def test_unscaled_remainder(self):
        part = NumberComponent(
            TextSpan(0, 3),
            Decimal("250"),
        )

        self.assertEqual(part.value, Decimal("250"))

    def test_long_coefficient_preserves_precision(self):
        digits = "12345678901234567890123456789"

        span = TextSpan(0, len(digits + " hundred"))

        part = NumberComponent(
            span,
            Decimal(digits),
            100,
        )

        self.assertEqual(part.value, Decimal(digits + "00"))

    def test_invalid_multiplier(self):
        for multiplier in (0, -100, 10, 10_000):
            with self.subTest(multiplier=multiplier):
                with self.assertRaises(ValueError):
                    NumberComponent(
                        TextSpan(0, 1),
                        Decimal("2"),
                        multiplier,
                    )

    def test_invalid_coefficient(self):
        for raw in ("-2", "NaN", "Infinity"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    NumberComponent(
                        TextSpan(0, 1),
                        Decimal(raw),
                    )


class TestMixedNumber(TestCase):

    def test_supported_number_forms(self):
        forms = get_args(get_type_hints(NumberExpression)["form"])

        for form in ("digits", "spelled_out", "mixed"):
            self.assertIn(form, forms)

    def test_integer_and_original_offsets(self):
        text = "About 2 million people."

        span = TextSpan(6, 15)

        number = MixedNumber(
            span,
            Decimal("2000000"),
        )

        result = number.as_expression()

        self.assertEqual(
            result,
            NumberExpression(span, "mixed", kind="integer"),
        )

        self.assertEqual(
            result.span.extract(text),
            "2 million",
        )

    def test_decimal_style_survives_whole_value(self):
        span = TextSpan(0, 11)

        part = NumberComponent(
            span,
            Decimal("1.5"),
            1_000_000,
        )

        number = MixedNumber(
            span,
            part.value,
            has_decimal=True,
        )

        self.assertEqual(number.as_expression().kind, "decimal")

    def test_signed_currency_has_priority(self):
        text = "-S$1.5 million"

        span = TextSpan(0, len(text))

        number = MixedNumber(
            span,
            Decimal("-1500000"),
            currency="S$",
            has_decimal=True,
        )

        self.assertEqual(number.value, Decimal("-1500000"))
        self.assertEqual(number.as_expression().kind, "currency")
        self.assertTrue(number.has_decimal)

    def test_invalid_currency(self):
        for symbol in ("", "%", "USD", "$$"):
            with self.subTest(symbol=symbol):
                with self.assertRaises(ValueError):
                    MixedNumber(
                        TextSpan(0, 9),
                        Decimal("2000000"),
                        currency=symbol,
                    )

    def test_invalid_value(self):
        for raw in ("NaN", "Infinity", "-Infinity", "1.25"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    MixedNumber(
                        TextSpan(0, 9),
                        Decimal(raw),
                    )

    def test_invalid_spans(self):
        for start, end in ((-1, 4), (2, 2), (4, 2)):
            with self.subTest(start=start, end=end):
                with self.assertRaises(ValueError):
                    MixedNumber(
                        TextSpan(start, end),
                        Decimal("10"),
                    )

                with self.assertRaises(ValueError):
                    NumberComponent(
                        TextSpan(start, end),
                        Decimal("10"),
                    )