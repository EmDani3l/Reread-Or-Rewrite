"""Phase 3.5.3.5.5.1 tests for numerical range endpoints."""

from decimal import Decimal
from unittest import TestCase

from analysis.passage import TextSpan
from analysis.ranges import (
    DigitEndpoint,
    compatible_digit_units,
    find_connector_ranges,
    find_dash_ranges,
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


class TestDashRanges(TestCase):

    def check_range(self, raw: str, left: str, right: str) -> None:
        """Check a recognised range and both original endpoints."""

        results = find_dash_ranges(raw)

        self.assertEqual(len(results), 1)

        result = results[0]

        self.assertEqual(result.kind, "range")
        self.assertEqual(result.format_type, "dash_range")
        self.assertEqual(result.span.extract(raw), raw)

        self.assertEqual(
            tuple(s.extract(raw) for s in result.excluded_spans),
            (left, right),
        )

    def check_rejected(self, *examples: str) -> None:
        """Check that none of the examples produce a range."""

        for raw in examples:
            with self.subTest(raw=raw):
                self.assertEqual(find_dash_ranges(raw), ())

    def test_supported_dashes(self):
        for dash in ("-", "‐", "‑", "–", "—"):
            with self.subTest(dash=dash):
                self.check_range(f"10{dash}20", "10", "20")

    def test_spacing_and_offsets(self):
        text = "Pages: 10 – 20."

        result, = find_dash_ranges(text)

        self.assertEqual(result.kind, "range")
        self.assertEqual(result.span, TextSpan(7, 14))

        self.assertEqual(
            result.excluded_spans,
            (TextSpan(7, 9), TextSpan(12, 14)),
        )

    def test_ambiguous_ascii_hyphens(self):
        for raw in (
            "10 - 20",
            "10- 20",
            "10 -20",
            "10\t-\t20",
        ):
            with self.subTest(raw=raw):
                result, = find_dash_ranges(raw)

                self.assertEqual(result.kind, "ambiguous")
                self.assertEqual(
                    result.format_type,
                    "range_or_subtraction",
                )

                self.assertEqual(
                    tuple(s.extract(raw) for s in result.excluded_spans),
                    ("10", "20"),
                )

    def test_decimal_order(self):
        self.check_range("9.9–10.01", "9.9", "10.01")
        self.check_range("1,000–2,500.75", "1,000", "2,500.75")

    def test_signed_endpoints(self):
        self.check_range("-10–-5", "-10", "-5")
        self.check_range("-5 — +5", "-5", "+5")

    def test_currency_ranges(self):
        self.check_range("S$10-S$20", "S$10", "S$20")
        self.check_range("$10–20", "$10", "20")

    def test_percentage_ranges(self):
        self.check_range("10%-20%", "10%", "20%")
        self.check_range("10–20%", "10", "20%")

    def test_reject_conflicting_units(self):
        self.check_rejected(
            "$10–€20",
            "$10–20%",
            "10%–20",
            "10–$20",
        )

    def test_reject_non_ascending_values(self):
        self.check_rejected(
            "20–10",
            "10-10",
            "10.0–10",
            "20 - 10",
        )

    def test_reject_unreliable_signs(self):
        self.check_rejected(
            "-10--5",
            "10--20",
            "-5-10",
            "10−20",
        )

    def test_reject_arithmetic(self):
        self.check_rejected(
            "10-20=−10",
            "x = 10 - 20",
            "5 + 10-20",
            "10-20 × 3",
            "(10-20) / 2",
            "3 * (10-20)",
            "O(10-20)",
            "2(10-20)",
            "O(10–20)",
            "100 +10–20",
        )

    def test_reject_chains_and_partial_expressions(self):
        self.check_rejected(
            "10-20-30",
            "2026-01-02",
            "12:10–20:30",
            "1/2–3/4",
            "1:2–3:4",
            "10–20 / 30",
        )

    def test_reject_identifiers_and_compounds(self):
        self.check_rejected(
            "COVID-19",
            "20-year-old",
            "ID10-20",
            "10-20-year-old",
        )

    def test_reject_bad_formatting(self):
        self.check_rejected(
            "1,25–20",
            "1.2.3–4",
            "$$10–20",
            "10–20%%",
            "10–\n20",
        )

    def test_ignore_references(self):
        text = "See https://example.com/10-20 or 30-40@example.org and 50–60."

        results = find_dash_ranges(text)

        self.assertEqual(
            [r.span.extract(text) for r in results],
            ["50–60"],
        )

    def test_multiple_results_in_source_order(self):
        text = "10–20, then 3 - 4, then 10–20."

        results = find_dash_ranges(text)

        self.assertEqual(
            [r.span.extract(text) for r in results],
            ["10–20", "3 - 4", "10–20"],
        )

        self.assertEqual(
            [r.span.start for r in results],
            [0, 12, 24],
        )


class TestConnectorRanges(TestCase):

    def check_range(
        self,
        raw: str,
        form: str,
        left: str,
        right: str,
    ) -> None:
        """Check the complete expression, format and both endpoints."""

        results = find_connector_ranges(raw)

        self.assertEqual(len(results), 1)

        result = results[0]

        self.assertEqual(result.kind, "range")
        self.assertEqual(result.format_type, form)
        self.assertEqual(result.span.extract(raw), raw)

        self.assertEqual(
            tuple(s.extract(raw) for s in result.excluded_spans),
            (left, right),
        )

    def check_rejected(self, *examples: str) -> None:
        """Check that none of the examples produce a written range."""

        for raw in examples:
            with self.subTest(raw=raw):
                self.assertEqual(find_connector_ranges(raw), ())

    def test_plain_to(self):
        self.check_range(
            "10 to 20",
            "to",
            "10",
            "20",
        )

    def test_full_prefix_and_descending_values(self):
        self.check_range(
            "from 100 to 50",
            "from_to",
            "100",
            "50",
        )

    def test_between_and_offsets(self):
        text = "Use between 5 and 10 pages."

        result, = find_connector_ranges(text)

        self.assertEqual(result.span, TextSpan(4, 20))

        self.assertEqual(
            result.excluded_spans,
            (TextSpan(12, 13), TextSpan(18, 20)),
        )

    def test_capitalisation_and_spacing(self):
        self.check_range(
            "FROM\t10  To  20",
            "from_to",
            "10",
            "20",
        )

    def test_spelled_out_numbers(self):
        self.check_range(
            "between five and ten",
            "between_and",
            "five",
            "ten",
        )

        self.check_range(
            "twenty-one to thirty",
            "to",
            "twenty-one",
            "thirty",
        )

    def test_mixed_endpoints(self):
        self.check_range(
            "from 20 to ten",
            "from_to",
            "20",
            "ten",
        )

        self.check_range(
            "between five and 10",
            "between_and",
            "five",
            "10",
        )

    def test_internal_and(self):
        self.check_range(
            "from one hundred and twenty to two hundred",
            "from_to",
            "one hundred and twenty",
            "two hundred",
        )

    def test_between_hundreds(self):
        self.check_range(
            "between one hundred and two hundred",
            "between_and",
            "one hundred",
            "two hundred",
        )

        self.check_range(
            "between one hundred and twenty and two hundred",
            "between_and",
            "one hundred and twenty",
            "two hundred",
        )

    def test_signed_and_decimal_values(self):
        self.check_range(
            "from -2.5 to +3",
            "from_to",
            "-2.5",
            "+3",
        )

    def test_shared_units(self):
        self.check_range(
            "S$10 to 20",
            "to",
            "S$10",
            "20",
        )

        self.check_range(
            "five to 10%",
            "to",
            "five",
            "10%",
        )

        self.check_range(
            "$10 to twenty",
            "to",
            "$10",
            "twenty",
        )

    def test_reject_incompatible_units(self):
        self.check_rejected(
            "$10 to €20",
            "$10 to 20%",
            "five to $10",
            "10% to twenty",
        )

    def test_reject_ordinary_and(self):
        self.check_rejected(
            "five and ten",
            "10 and 20",
            "one hundred and twenty",
        )

    def test_reject_mismatched_connectors(self):
        self.check_rejected(
            "between 10 to 20",
            "from 10 and 20",
            "10 towards 20",
        )

    def test_reject_broken_or_partial_ranges(self):
        self.check_rejected(
            "10, to 20",
            "10 to\n20",
            "10 apples to 20",
            "1/2 to 3/4",
            "10:30 to 12:30",
            "10-20",
        )

    def test_chain_uses_first_pair(self):
        text = "10 to 20 to 30"

        results = find_connector_ranges(text)

        self.assertEqual(
            [r.span.extract(text) for r in results],
            ["10 to 20"],
        )

    def test_multiple_ranges_in_order(self):
        text = "From 5 to ten, then between 20 and 30."

        results = find_connector_ranges(text)

        self.assertEqual(
            [r.span.extract(text) for r in results],
            ["From 5 to ten", "between 20 and 30"],
        )