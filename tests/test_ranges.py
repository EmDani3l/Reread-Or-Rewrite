"""Phase 3.5.3.5.5.1 tests for numerical range endpoints."""

from decimal import Decimal
from unittest import TestCase

from analysis.passage import TextSpan
from analysis.ranges import (
    DigitEndpoint,
    compatible_digit_units,
    parse_digit_endpoint,
)


class TestDigitEndpoints(TestCase):

    def endpoint(self, raw: str) -> DigitEndpoint:
        """Parse an endpoint that is expected to be valid."""

        result = parse_digit_endpoint(raw, TextSpan(0, len(raw)))

        if result is None:
            self.fail(f"Expected a valid endpoint for {raw!r}")

        return result

    def test_integer_and_decimal(self):
        self.assertEqual(
            self.endpoint("10"),
            DigitEndpoint(TextSpan(0, 2), Decimal("10")),
        )

        self.assertEqual(
            self.endpoint("1,250.75").value,
            Decimal("1250.75"),
        )

    def test_signed_values(self):
        self.assertEqual(
            self.endpoint("-5").value,
            Decimal("-5"),
        )

        self.assertEqual(
            self.endpoint("+3.25").value,
            Decimal("3.25"),
        )

    def test_decimal_precision(self):
        self.assertLess(
            self.endpoint("1.00000000000000001").value,
            self.endpoint("1.00000000000000002").value,
        )

    def test_percentage_keeps_written_scale(self):
        self.assertEqual(
            self.endpoint("-12.5%"),
            DigitEndpoint(
                TextSpan(0, 6),
                Decimal("-12.5"),
                is_percentage=True,
            ),
        )

    def test_currency_and_original_offsets(self):
        text = "Cost: -S$1,250.50."
        span = TextSpan(6, len(text) - 1)

        self.assertEqual(
            parse_digit_endpoint(text, span),
            DigitEndpoint(
                span,
                Decimal("-1250.50"),
                currency="S$",
            ),
        )

        self.assertEqual(span.extract(text), "-S$1,250.50")

    def test_reject_invalid_candidates(self):
        for raw in (
            "1,25",
            "1.2.3",
            "$10%",
            "--5",
            "10kg",
            "ten",
            "10–20",
        ):
            with self.subTest(raw=raw):
                self.assertIsNone(
                    parse_digit_endpoint(raw, TextSpan(0, len(raw)))
                )

    def test_compatible_units(self):
        for a, b in (
            ("10", "20.5"),
            ("$10", "$20"),
            ("S$10", "20"),
            ("10%", "20%"),
            ("10", "20%"),
        ):
            with self.subTest(a=a, b=b):
                self.assertTrue(
                    compatible_digit_units(
                        self.endpoint(a),
                        self.endpoint(b),
                    )
                )

    def test_conflicting_units(self):
        for a, b in (
            ("$10", "€20"),
            ("S$10", "$20"),
            ("$10", "20%"),
            ("10%", "£20"),
        ):
            with self.subTest(a=a, b=b):
                self.assertFalse(
                    compatible_digit_units(
                        self.endpoint(a),
                        self.endpoint(b),
                    )
                )

    def test_shared_symbol_direction(self):
        for a, b in (
            ("10", "$20"),
            ("10%", "20"),
        ):
            with self.subTest(a=a, b=b):
                self.assertFalse(
                    compatible_digit_units(
                        self.endpoint(a),
                        self.endpoint(b),
                    )
                )

    def test_unit_check_allows_descending_values(self):
        self.assertTrue(
            compatible_digit_units(
                self.endpoint("20"),
                self.endpoint("10"),
            )
        )