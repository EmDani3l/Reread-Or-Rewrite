"""Phase 3.5.3.5.6.6.1 — Tests for resolved mixed range objects."""

from dataclasses import replace
from decimal import Decimal
from unittest import TestCase

from analysis.mixed_numbers import NumberComponent, ParsedComponent
from analysis.mixed_ranges import MixedNumberRange, RangeEndpoint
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