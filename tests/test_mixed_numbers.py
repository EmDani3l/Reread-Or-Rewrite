"""Phase 3.5.3.5.6.1 tests using hand-labelled numerical expressions."""

from decimal import Decimal
from typing import get_args, get_type_hints
from unittest import TestCase

from analysis.mixed_numbers import (
    MixedNumber,
    NumberComponent,
    parse_digit_scale,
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


class TestDigitScale(TestCase):

    def parse(self, text: str) -> MixedNumber:
        """Parse a mixed numerical expression expected to be valid."""

        result = parse_digit_scale(text)

        if result is None:
            self.fail(f"Expected a mixed number for {text!r}")

        return result

    def check_rejected(self, *examples: str) -> None:
        """Check that unsupported expressions are rejected."""

        for text in examples:
            with self.subTest(text=text):
                self.assertIsNone(parse_digit_scale(text))

    def test_four_scales(self):
        for text, expected in (
            ("2 hundred", "200"),
            ("5 thousand", "5000"),
            ("3 million", "3000000"),
            ("4 billion", "4000000000"),
        ):
            with self.subTest(text=text):
                number = self.parse(text)

                self.assertEqual(number.value, Decimal(expected))
                self.assertEqual(number.as_expression().form, "mixed")
                self.assertEqual(number.as_expression().kind, "integer")

    def test_decimal_scale(self):
        number = self.parse("1.5 million")

        self.assertEqual(number.value, Decimal("1500000"))
        self.assertTrue(number.has_decimal)
        self.assertEqual(number.as_expression().kind, "decimal")

    def test_written_decimal_zeroes(self):
        number = self.parse("1.00 million")

        self.assertEqual(number.value, self.parse("1 million").value)
        self.assertTrue(number.has_decimal)
        self.assertFalse(self.parse("1 million").has_decimal)

    def test_grouped_digits(self):
        self.assertEqual(
            self.parse("1,250.50 thousand").value,
            Decimal("1250500"),
        )

    def test_signs_and_zero(self):
        self.assertEqual(
            self.parse("-2 million").value,
            Decimal("-2000000"),
        )

        self.assertEqual(
            self.parse("+3 billion").value,
            Decimal("3000000000"),
        )

        self.assertEqual(
            self.parse("0 hundred").value,
            Decimal("0"),
        )

    def test_signed_decimal_currency(self):
        number = self.parse("-S$1.25 million")

        self.assertEqual(number.value, Decimal("-1250000"))
        self.assertEqual(number.currency, "S$")
        self.assertTrue(number.has_decimal)
        self.assertEqual(number.as_expression().kind, "currency")

    def test_currency_prefixes(self):
        for symbol in ("$", "S$", "£", "€", "¥"):
            with self.subTest(symbol=symbol):
                number = self.parse(f"{symbol}500 thousand")

                self.assertEqual(number.currency, symbol)
                self.assertEqual(number.value, Decimal("500000"))

    def test_capitalisation_and_spacing(self):
        text = "2  \tMiLLiOn"

        number = self.parse(text)

        self.assertEqual(number.value, Decimal("2000000"))
        self.assertEqual(number.span.extract(text), text)

    def test_original_passage_offsets(self):
        text = "The budget was S$1.5 million."

        start = text.index("S$")
        span = TextSpan(start, len(text) - 1)

        self.assertEqual(
            parse_digit_scale(text, span),
            MixedNumber(
                span,
                Decimal("1500000"),
                currency="S$",
                has_decimal=True,
            ),
        )

    def test_long_negative_coefficient(self):
        digits = "12345678901234567890123456789"

        number = self.parse(f"-{digits} hundred")

        self.assertEqual(
            number.value,
            Decimal("-" + digits + "00"),
        )

    def test_reject_bad_digit_formatting(self):
        self.check_rejected(
            "1,25 million",
            "1.2.3 billion",
            "--5 hundred",
            "$-2 million",
            "$$3 thousand",
            "1e3 million",
        )

    def test_reject_percentages(self):
        self.check_rejected(
            "10% million",
            "$10% thousand",
            "1.5% billion",
        )

    def test_reject_unsupported_scale_words(self):
        self.check_rejected(
            "5 millions",
            "2 trillion",
            "10 K",
            "5 apples",
            "2 M",
        )

    def test_reject_bad_separators(self):
        self.check_rejected(
            "5million",
            "5-million",
            "5\nmillion",
            "5, million",
        )

    def test_require_one_complete_pair(self):
        self.check_rejected(
            "",
            "5",
            "million",
            "one million",
            "3 million 500 thousand",
            "1 to 2 million",
            "about 5 million",
            "5 million dollars",
        )