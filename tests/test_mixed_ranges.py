"""Phase 3.5.3.5.6.6.1 — Tests for resolved mixed range objects."""

from dataclasses import replace
from decimal import Decimal
from unittest import TestCase

from analysis.mixed_numbers import NumberComponent, ParsedComponent
from analysis.mixed_ranges import (
    MixedNumberRange,
    RangeEndpoint,
    _endpoint_span,
    _parse_digit_endpoint,
)
from analysis.passage import TextSpan


class TestMixedRangeModels(TestCase):
    def setUp(self):
        # "2 million to 5 million"
        self.left = RangeEndpoint(
            TextSpan(0, 9),
            Decimal("2000000"),
            "mixed",
            scale=1_000_000,
        )

        self.right = RangeEndpoint(
            TextSpan(13, 22),
            Decimal("5000000"),
            "mixed",
            scale=1_000_000,
        )

        self.pair = MixedNumberRange(
            self.left,
            self.right,
            TextSpan(10, 12),
            "to",
        )

    def test_explicit_range(self):
        text = "2 million to 5 million"

        self.assertEqual(self.pair.span.extract(text), text)
        self.assertEqual(
            self.pair.connector_span.extract(text),
            "to",
        )
        self.assertEqual(self.pair.direction, "ascending")
        self.assertIsNone(self.pair.currency)

    def test_spelled_out_and_mixed_endpoints(self):
        text = "two million to 5 million"

        pair = MixedNumberRange(
            replace(
                self.left,
                span=TextSpan(0, 11),
                form="spelled_out",
            ),
            replace(
                self.right,
                span=TextSpan(15, 24),
            ),
            TextSpan(12, 14),
            "to",
        )

        self.assertEqual(
            pair.first.span.extract(text),
            "two million",
        )
        self.assertEqual(
            pair.second.span.extract(text),
            "5 million",
        )
        self.assertEqual(pair.direction, "ascending")

    def test_shared_scale_and_currency(self):
        text = "between S$2 and 5 million"

        left = RangeEndpoint(
            TextSpan(8, 11),
            Decimal("2000000"),
            "digits",
            scale=1_000_000,
            scale_inherited=True,
            currency="S$",
        )

        right = RangeEndpoint(
            TextSpan(16, 25),
            Decimal("5000000"),
            "mixed",
            scale=1_000_000,
            currency="S$",
            currency_inherited=True,
        )

        pair = MixedNumberRange(
            left,
            right,
            TextSpan(12, 15),
            "between_and",
            TextSpan(0, 7),
        )

        self.assertEqual(pair.currency, "S$")
        self.assertEqual(pair.first.span.extract(text), "S$2")
        self.assertEqual(
            pair.second.span.extract(text),
            "5 million",
        )
        self.assertTrue(pair.first.scale_inherited)
        self.assertTrue(pair.second.currency_inherited)

        result = pair.as_expression()

        self.assertEqual(result.kind, "range")
        self.assertEqual(result.format_type, "between_and")
        self.assertEqual(result.span.extract(text), text)
        self.assertEqual(
            result.excluded_spans,
            (left.span, right.span),
        )

    def test_descending_written_range(self):
        text = "from 5 million to 2 million"

        pair = MixedNumberRange(
            replace(self.right, span=TextSpan(5, 14)),
            replace(self.left, span=TextSpan(18, 27)),
            TextSpan(15, 17),
            "from_to",
            TextSpan(0, 4),
        )

        self.assertEqual(pair.direction, "descending")
        self.assertEqual(pair.span.extract(text), text)
        self.assertGreater(
            pair.first.value,
            pair.second.value,
        )

    def test_equal_written_endpoints(self):
        pair = replace(
            self.pair,
            second=replace(
                self.right,
                value=self.left.value,
            ),
        )

        self.assertEqual(pair.direction, "equal")

    def test_dash_compares_resolved_values(self):
        text = "500 thousand–2 million"

        pair = MixedNumberRange(
            RangeEndpoint(
                TextSpan(0, 12),
                Decimal("500000"),
                "mixed",
                scale=1_000,
            ),
            replace(self.left, span=TextSpan(13, 22)),
            TextSpan(12, 13),
            "dash_range",
        )

        self.assertEqual(pair.direction, "ascending")
        self.assertEqual(pair.span.extract(text), text)

    def test_non_increasing_dash_rejected(self):
        for value in ("2000000", "1000000"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    replace(
                        self.pair,
                        format_type="dash_range",
                        second=replace(
                            self.right,
                            value=Decimal(value),
                        ),
                    )

    def test_signed_decimal_endpoint(self):
        text = "-1.50 million"

        endpoint = RangeEndpoint(
            TextSpan(0, len(text)),
            Decimal("-1500000"),
            "mixed",
            scale=1_000_000,
            has_decimal=True,
        )

        self.assertEqual(endpoint.span.extract(text), text)
        self.assertTrue(endpoint.has_decimal)

    def test_invalid_values(self):
        for value in ("NaN", "Infinity", "-Infinity", "2.5"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    replace(
                        self.left,
                        value=Decimal(value),
                    )

    def test_invalid_endpoint_fields(self):
        with self.assertRaises(ValueError):
            replace(self.left, span=TextSpan(3, 3))

        with self.assertRaises(ValueError):
            replace(self.left, scale=10)

        with self.assertRaises(ValueError):
            replace(self.left, currency="XYZ")

        with self.assertRaises(ValueError):
            replace(self.left, currency_inherited=True)

    def test_connector_and_prefix_boundaries(self):
        with self.assertRaises(ValueError):
            replace(
                self.pair,
                connector_span=TextSpan(8, 12),
            )

        with self.assertRaises(ValueError):
            replace(self.pair, format_type="between_and")

        with self.assertRaises(ValueError):
            replace(
                self.pair,
                prefix_span=TextSpan(0, 1),
            )

    def test_currency_conflicts(self):
        left = replace(self.left, currency="$")
        right = replace(self.right, currency="€")

        with self.assertRaises(ValueError):
            replace(
                self.pair,
                first=left,
                second=right,
            )

        with self.assertRaises(ValueError):
            replace(
                self.pair,
                first=replace(
                    left,
                    currency_inherited=True,
                ),
                second=replace(
                    right,
                    currency="$",
                    currency_inherited=True,
                ),
            )

    def test_invalid_scale_inheritance(self):
        left = replace(
            self.left,
            form="digits",
            scale_inherited=True,
        )

        with self.assertRaises(ValueError):
            replace(
                self.pair,
                first=replace(left, scale=1_000),
            )

        with self.assertRaises(ValueError):
            replace(
                self.pair,
                first=replace(
                    left,
                    value=Decimal("6000000"),
                ),
            )

        with self.assertRaises(ValueError):
            replace(
                self.pair,
                second=replace(
                    left,
                    span=self.right.span,
                ),
            )

    def test_shared_coefficient_limit(self):
        right = replace(
            self.right,
            value=Decimal("1000000000"),
        )

        left = replace(
            self.left,
            form="digits",
            scale_inherited=True,
        )

        valid = replace(
            right,
            value=Decimal("999500000"),
            has_decimal=True,
        )

        pair = replace(
            self.pair,
            first=left,
            second=valid,
        )

        self.assertEqual(pair.direction, "ascending")

        with self.assertRaises(ValueError):
            replace(
                self.pair,
                first=left,
                second=right,
            )

    def test_ordinary_ranges_are_excluded(self):
        with self.assertRaises(ValueError):
            replace(
                self.pair,
                first=replace(
                    self.left,
                    form="spelled_out",
                ),
                second=replace(
                    self.right,
                    form="spelled_out",
                ),
            )

        with self.assertRaises(ValueError):
            replace(
                self.pair,
                first=RangeEndpoint(
                    TextSpan(0, 1),
                    Decimal("2"),
                    "digits",
                ),
                second=RangeEndpoint(
                    TextSpan(13, 14),
                    Decimal("5"),
                    "digits",
                ),
            )

    def test_multiple_components_preserve_positions(self):
        text = "2 million 500 thousand"

        parts = (
            ParsedComponent(
                NumberComponent(
                    TextSpan(0, 9),
                    Decimal("2"),
                    1_000_000,
                ),
                sign=None,
                currency=None,
                has_decimal=False,
            ),
            ParsedComponent(
                NumberComponent(
                    TextSpan(10, 22),
                    Decimal("500"),
                    1_000,
                ),
                sign=None,
                currency=None,
                has_decimal=False,
            ),
        )

        endpoint = RangeEndpoint(
            TextSpan(0, len(text)),
            Decimal("2500000"),
            "mixed",
            components=parts,
        )

        self.assertIsNone(endpoint.scale)

        self.assertEqual(
            [
                item.part.span.extract(text)
                for item in endpoint.components
            ],
            ["2 million", "500 thousand"],
        )

        with self.assertRaises(ValueError):
            replace(
                endpoint,
                components=parts[::-1],
            )


class TestDigitRangeEndpoints(TestCase):
    def read_digit(
        self,
        text: str,
        span: TextSpan | None = None,
    ) -> RangeEndpoint:
        endpoint = _parse_digit_endpoint(text, span)

        if endpoint is None:
            self.fail(f"Expected a digit endpoint for {text!r}")

        return endpoint

    def test_trim_horizontal_whitespace(self):
        text = " \t2  million\t "

        span = _endpoint_span(text)

        self.assertEqual(span, TextSpan(2, 12))

    def test_empty_candidates(self):
        for text in ("", " ", "\t", "  \t "):
            with self.subTest(text=text):
                self.assertIsNone(
                    _parse_digit_endpoint(text)
                )

        self.assertIsNone(
            _parse_digit_endpoint("5   7", TextSpan(1, 4))
        )

    def test_line_breaks_are_boundaries(self):
        for text in (
            "\n25",
            "25\r\n",
            "2\n5",
            "2\r5",
        ):
            with self.subTest(text=text):
                self.assertIsNone(_endpoint_span(text))

    def test_invalid_supplied_spans(self):
        for span in (
            TextSpan(-1, 1),
            TextSpan(0, 0),
            TextSpan(2, 1),
            TextSpan(0, 3),
        ):
            with self.subTest(span=span):
                with self.assertRaises(ValueError):
                    _parse_digit_endpoint("25", span)

    def test_zero_and_large_coefficients(self):
        for text, expected in (
            ("0", "0"),
            ("25", "25"),
            ("1,000", "1000"),
            ("1,500,000", "1500000"),
        ):
            with self.subTest(text=text):
                endpoint = self.read_digit(text)

                self.assertEqual(
                    endpoint.value,
                    Decimal(expected),
                )
                self.assertEqual(endpoint.form, "digits")
                self.assertIsNone(endpoint.scale)
                self.assertFalse(endpoint.has_decimal)

    def test_explicit_signs(self):
        for text, sign in (
            ("25", None),
            ("+25", "+"),
            ("-25", "-"),
        ):
            with self.subTest(text=text):
                endpoint = self.read_digit(text)
                component, = endpoint.components

                self.assertEqual(endpoint.value, Decimal(text))
                self.assertEqual(component.sign, sign)
                self.assertEqual(
                    component.part.coefficient,
                    Decimal("25"),
                )

    def test_decimal_formatting(self):
        for text in (
            "2.5",
            "2.50",
            "2.00",
            "0.00",
        ):
            with self.subTest(text=text):
                endpoint = self.read_digit(text)

                self.assertTrue(endpoint.has_decimal)
                self.assertEqual(
                    endpoint.value,
                    Decimal(text),
                )
                self.assertEqual(
                    endpoint.span.extract(text),
                    text,
                )

    def test_currency_symbols(self):
        for symbol in ("$", "S$", "£", "€", "¥"):
            with self.subTest(symbol=symbol):
                endpoint = self.read_digit(symbol + "500")

                self.assertEqual(endpoint.currency, symbol)
                self.assertFalse(endpoint.currency_inherited)
                self.assertFalse(endpoint.scale_inherited)

    def test_signed_grouped_currency_in_passage(self):
        text = "from \t-S$1,250.50  to S$2,000"

        candidate = TextSpan(4, text.index("to"))

        endpoint = self.read_digit(text, candidate)
        component, = endpoint.components

        self.assertEqual(
            endpoint.value,
            Decimal("-1250.50"),
        )
        self.assertEqual(endpoint.currency, "S$")
        self.assertEqual(
            endpoint.span.extract(text),
            "-S$1,250.50",
        )
        self.assertEqual(component.part.span, endpoint.span)
        self.assertEqual(component.sign, "-")
        self.assertTrue(endpoint.has_decimal)

    def test_selected_occurrence_keeps_its_position(self):
        text = "25 earlier, then 25 again"

        start = text.rindex("25")
        span = TextSpan(start, start + 2)

        endpoint = self.read_digit(text, span)

        self.assertEqual(endpoint.span, span)
        self.assertEqual(
            endpoint.components[0].part.span,
            span,
        )

    def test_endpoint_is_isolated_from_connector(self):
        text = "2–5 million"

        endpoint = self.read_digit(
            text,
            TextSpan(0, 1),
        )

        self.assertEqual(endpoint.value, Decimal("2"))
        self.assertIsNone(endpoint.scale)
        self.assertFalse(endpoint.scale_inherited)

    def test_reject_other_endpoint_forms(self):
        for text in (
            "five",
            "two hundred",
            "2 million",
            "S$2.50 billion",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    _parse_digit_endpoint(text)
                )

    def test_reject_other_numerical_formats(self):
        for text in (
            "25%",
            "1/2",
            "10:30",
            "25/12/2026",
            "2–5",
            "2 to 5",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    _parse_digit_endpoint(text)
                )

    def test_require_complete_valid_digits(self):
        for text in (
            "1,25",
            "1.2.3",
            "--5",
            "$-2",
            "2M",
            "2 5",
            "25!",
            "25 people",
            "about 25",
            "25 and",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    _parse_digit_endpoint(text)
                )