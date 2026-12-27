"""Phase 3.5.3.5.6.6.1 — Tests for resolved mixed range objects."""

from dataclasses import replace
from decimal import Decimal
from unittest import TestCase

from analysis.mixed_numbers import NumberComponent, ParsedComponent
from analysis.mixed_ranges import (
    EndpointResolution,
    MixedNumberRange,
    RangeEndpoint,
    _endpoint_span,
    _parse_digit_endpoint,
    _parse_mixed_endpoint,
    _parse_spelled_endpoint,
    find_mixed_ranges,
    parse_mixed_range,
    parse_range_endpoint,
    resolve_range_endpoints,
)
from analysis.passage import SpecialNumberExpression, TextSpan
from analysis.words import extract_word_spans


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


class TestSpelledRangeEndpoints(TestCase):
    def read_spelled(
        self,
        text: str,
        span: TextSpan | None = None,
    ) -> RangeEndpoint:
        endpoint = _parse_spelled_endpoint(text, span)

        if endpoint is None:
            self.fail(f"Expected a spelled-out endpoint for {text!r}")

        return endpoint

    def test_single_components(self):
        cases = (
            ("zero", 0, 1),
            ("seven", 7, 1),
            ("twenty-five", 25, 1),
            ("twenty five", 25, 1),
            ("a hundred", 1, 100),
            ("five hundred", 5, 100),
            ("twenty thousand", 20, 1_000),
            ("a million", 1, 1_000_000),
            ("five billion", 5, 1_000_000_000),
        )

        for text, coefficient, multiplier in cases:
            with self.subTest(text=text):
                result = self.read_spelled(text)

                self.assertEqual(
                    result.value,
                    Decimal(coefficient * multiplier),
                )
                self.assertEqual(
                    result.scale,
                    multiplier if multiplier > 1 else None,
                )
                self.assertEqual(len(result.components), 1)

                part = result.components[0].part

                self.assertEqual(part.span, TextSpan(0, len(text)))
                self.assertEqual(part.coefficient, Decimal(coefficient))
                self.assertEqual(part.multiplier, multiplier)

    def test_hundreds_inside_a_larger_coefficient(self):
        for text in (
            "two hundred and fifty thousand",
            "two hundred fifty thousand",
        ):
            with self.subTest(text=text):
                result = self.read_spelled(text)

                self.assertEqual(result.value, Decimal(250_000))
                self.assertEqual(result.scale, 1_000)
                self.assertEqual(len(result.components), 1)

                part = result.components[0].part

                self.assertEqual(part.coefficient, Decimal(250))
                self.assertEqual(part.span.extract(text), text)

    def test_final_hundred_with_remainder(self):
        for text in (
            "two hundred and fifty",
            "two hundred fifty",
        ):
            with self.subTest(text=text):
                result = self.read_spelled(text)

                self.assertEqual(result.value, Decimal(250))
                self.assertIsNone(result.scale)

                self.assertEqual(
                    [c.part.span.extract(text) for c in result.components],
                    ["two hundred", "fifty"],
                )

    def test_multiple_scales_and_remainder(self):
        text = (
            "two million three hundred and fifty thousand "
            "four hundred and twenty"
        )

        result = self.read_spelled(text)

        self.assertEqual(result.value, Decimal(2_350_420))
        self.assertIsNone(result.scale)

        self.assertEqual(
            [
                (
                    c.part.span.extract(text),
                    c.part.coefficient,
                    c.part.multiplier,
                )
                for c in result.components
            ],
            [
                ("two million", 2, 1_000_000),
                ("three hundred and fifty thousand", 350, 1_000),
                ("four hundred", 4, 100),
                ("twenty", 20, 1),
            ],
        )

    def test_multiple_groups_ending_in_a_scale(self):
        result = self.read_spelled("two million five hundred thousand")

        self.assertEqual(result.value, Decimal(2_500_000))
        self.assertIsNone(result.scale)

        self.assertEqual(
            [c.part.multiplier for c in result.components],
            [1_000_000, 1_000],
        )

    def test_connector_gap_and_capitalisation(self):
        text = " \tTwo  Thousand\tAND  Fifty\t"

        result = self.read_spelled(text)
        first, second = result.components

        self.assertEqual(
            result.span.extract(text),
            "Two  Thousand\tAND  Fifty",
        )
        self.assertEqual(first.part.span.extract(text), "Two  Thousand")
        self.assertEqual(second.part.span.extract(text), "Fifty")

        self.assertEqual(
            text[first.part.span.end:second.part.span.start],
            "\tAND  ",
        )

    def test_absolute_positions_in_repeated_text(self):
        phrase = "one thousand and one"
        text = f"{phrase} to {phrase} people"

        start = text.rindex(phrase)
        span = TextSpan(start, start + len(phrase))

        result = self.read_spelled(text, span)

        self.assertEqual(result.span, span)

        self.assertEqual(
            result.components[0].part.span,
            TextSpan(start, start + 12),
        )
        self.assertEqual(
            result.components[1].part.span,
            TextSpan(span.end - 3, span.end),
        )

    def test_no_inherited_information(self):
        result = self.read_spelled("two million five thousand")

        self.assertEqual(result.form, "spelled_out")
        self.assertIsNone(result.currency)
        self.assertFalse(result.has_decimal)
        self.assertFalse(result.scale_inherited)
        self.assertFalse(result.currency_inherited)

        for component in result.components:
            self.assertEqual(component.coefficient_form, "spelled_out")
            self.assertIsNone(component.sign)
            self.assertIsNone(component.currency)
            self.assertFalse(component.has_decimal)

    def test_reject_incomplete_or_invalid_cardinals(self):
        for text in (
            "a",
            "hundred",
            "five six",
            "two million million",
            "two hundred and",
            "twelve hundred",
            "one trillion",
        ):
            with self.subTest(text=text):
                self.assertIsNone(_parse_spelled_endpoint(text))

    def test_reject_other_numerical_forms(self):
        for text in (
            "5",
            "2 million",
            "two thousand 5",
            "$five million",
            "negative five",
            "one point five",
            "five percent",
        ):
            with self.subTest(text=text):
                self.assertIsNone(_parse_spelled_endpoint(text))

    def test_reject_partial_matches_and_line_breaks(self):
        for text in (
            "",
            " \t",
            "two\nmillion",
            "one\rtwo",
            "five.",
            "five million people",
            "from five",
            "two to five",
        ):
            with self.subTest(text=text):
                self.assertIsNone(_parse_spelled_endpoint(text))

    def test_invalid_supplied_span(self):
        with self.assertRaises(ValueError):
            _parse_spelled_endpoint("five", TextSpan(0, 5))


class TestRangeEndpointParsing(TestCase):
    def read_endpoint(
        self,
        text: str,
        span: TextSpan | None = None,
    ) -> RangeEndpoint:
        result = parse_range_endpoint(text, span)

        if result is None:
            self.fail(f"Expected an endpoint for {text!r}, span={span!r}")

        return result

    def test_mixed_single_scales(self):
        for word, scale in (
            ("hundred", 100),
            ("thousand", 1_000),
            ("million", 1_000_000),
            ("billion", 1_000_000_000),
        ):
            with self.subTest(word=word):
                text = f"2 {word}"
                result = self.read_endpoint(text)

                self.assertEqual(result.form, "mixed")
                self.assertEqual(result.value, Decimal(2 * scale))
                self.assertEqual(result.scale, scale)
                self.assertEqual(len(result.components), 1)
                self.assertEqual(
                    result.components[0].part.span,
                    result.span,
                )

    def test_signed_decimal_currency(self):
        text = "-$2.50 million"
        result = self.read_endpoint(text)

        self.assertEqual(result.value, Decimal("-2500000"))
        self.assertEqual(result.currency, "$")
        self.assertTrue(result.has_decimal)
        self.assertEqual(result.components[0].sign, "-")
        self.assertEqual(
            result.components[0].part.coefficient,
            Decimal("2.50"),
        )
        self.assertEqual(result.span.extract(text), text)

    def test_multiple_scales(self):
        result = self.read_endpoint("2 million 500 thousand")

        self.assertEqual(result.value, Decimal(2_500_000))
        self.assertIsNone(result.scale)

        self.assertEqual(
            [c.part.multiplier for c in result.components],
            [1_000_000, 1_000],
        )

    def test_spelled_out_first_component(self):
        result = self.read_endpoint("two million 500 thousand")

        self.assertEqual(result.form, "mixed")
        self.assertEqual(result.value, Decimal(2_500_000))

        self.assertEqual(
            [c.coefficient_form for c in result.components],
            ["spelled_out", "digits"],
        )

    def test_multiple_form_changes(self):
        text = "2 million five thousand and 20"
        result = self.read_endpoint(text)

        self.assertEqual(result.value, Decimal(2_005_020))
        self.assertIsNone(result.scale)

        self.assertEqual(
            [c.coefficient_form for c in result.components],
            ["digits", "spelled_out", "digits"],
        )

        self.assertEqual(
            [c.part.span.extract(text) for c in result.components],
            ["2 million", "five thousand", "20"],
        )

    def test_spelled_out_remainder(self):
        result = self.read_endpoint("2 thousand and twenty-five")

        self.assertEqual(result.value, Decimal(2_025))
        self.assertIsNone(result.scale)
        self.assertEqual(
            result.components[-1].coefficient_form,
            "spelled_out",
        )

    def test_repeated_endpoint_offsets(self):
        phrase = "2 million 500 thousand"
        text = f"{phrase} to \t{phrase}  people"

        start = text.rindex(phrase)
        end = start + len(phrase)

        result = self.read_endpoint(
            text,
            TextSpan(start - 2, end + 2),
        )

        self.assertEqual(result.span, TextSpan(start, end))

        first, second = result.components

        self.assertEqual(
            first.part.span,
            TextSpan(start, start + len("2 million")),
        )
        self.assertEqual(
            second.part.span,
            TextSpan(end - len("500 thousand"), end),
        )

    def test_connector_outside_the_span(self):
        text = "from 2 million and 20 to 3 million"
        span = TextSpan(text.index("2"), text.index(" to "))

        result = self.read_endpoint(text, span)

        self.assertEqual(result.value, Decimal(2_000_020))

        first, second = result.components

        self.assertEqual(
            text[first.part.span.end:second.part.span.start],
            " and ",
        )
        self.assertEqual(second.part.span.extract(text), "20")

    def test_equivalent_values_keep_distinct_forms(self):
        for text, form, scale in (
            ("2,000,000", "digits", None),
            ("two million", "spelled_out", 1_000_000),
            ("2 million", "mixed", 1_000_000),
        ):
            with self.subTest(text=text):
                result = self.read_endpoint(text)

                self.assertEqual(result.form, form)
                self.assertEqual(result.value, Decimal(2_000_000))
                self.assertEqual(result.scale, scale)
                self.assertEqual(result.span.extract(text), text)

    def test_mixed_parser_rejects_other_forms(self):
        for text in (
            "2",
            "2.50",
            "two",
            "two million",
            "five hundred",
        ):
            with self.subTest(text=text):
                self.assertIsNone(_parse_mixed_endpoint(text))

    def test_reject_partial_matches(self):
        for text in (
            "about 2 million",
            "2 million people",
            "2 million!",
            "(2 million)",
            "2 million and",
            "2 million to 3 million",
        ):
            with self.subTest(text=text):
                self.assertIsNone(parse_range_endpoint(text))

    def test_reject_invalid_groups_and_special_formats(self):
        for text in (
            "2 million 3 million",
            "2 thousand 5 million",
            "2 million 3 billion",
            "2 million%",
            "1/2",
            "10:30",
            "2–5",
            "25%",
        ):
            with self.subTest(text=text):
                self.assertIsNone(parse_range_endpoint(text))

    def test_blank_and_multiline_candidates(self):
        for text in (
            "",
            " \t",
            "2\nmillion",
            "2\r\nmillion",
            "two\nmillion",
        ):
            with self.subTest(text=text):
                self.assertIsNone(parse_range_endpoint(text))

    def test_invalid_spans_raise_value_error(self):
        for span in (
            TextSpan(-1, 1),
            TextSpan(1, 1),
            TextSpan(0, 10),
        ):
            with self.subTest(span=span):
                with self.assertRaises(ValueError):
                    parse_range_endpoint("2 million", span)

    def test_neighbouring_endpoint_does_not_supply_metadata(self):
        text = "2 to $5 million"

        first = self.read_endpoint(text, TextSpan(0, 1))

        second = self.read_endpoint(
            text,
            TextSpan(text.index("$"), len(text)),
        )

        self.assertEqual(first.value, Decimal(2))
        self.assertIsNone(first.scale)
        self.assertIsNone(first.currency)

        self.assertEqual(second.scale, 1_000_000)
        self.assertEqual(second.currency, "$")

        for result in (first, second):
            self.assertFalse(result.scale_inherited)
            self.assertFalse(result.currency_inherited)

    def test_parsed_endpoints_fit_range_model(self):
        text = "2 million to three million"
        index = text.index("to")

        first = self.read_endpoint(
            text,
            TextSpan(0, index),
        )

        second = self.read_endpoint(
            text,
            TextSpan(index + 2, len(text)),
        )

        result = MixedNumberRange(
            first=first,
            second=second,
            connector_span=TextSpan(index, index + 2),
            format_type="to",
        )

        self.assertEqual(result.span.extract(text), text)
        self.assertEqual(
            result.excluded_spans,
            (first.span, second.span),
        )
        self.assertEqual(result.as_expression().span, result.span)


class TestEndpointResolution(TestCase):
    def read(self, text: str) -> RangeEndpoint:
        endpoint = parse_range_endpoint(text)

        if endpoint is None:
            self.fail(f"Could not parse {text!r}")

        return endpoint

    def resolve(
        self,
        left: str,
        right: str,
        *,
        is_dash: bool = False,
    ) -> EndpointResolution:
        result = resolve_range_endpoints(
            self.read(left),
            self.read(right),
            is_dash=is_dash,
        )

        if result is None:
            self.fail(f"Unexpected exclusion for {left!r}, {right!r}")

        return result

    def test_inherit_all_scales(self):
        for left, right, scale in (
            ("3", "five hundred", 100),
            ("500", "800 thousand", 1_000),
            ("two", "5 million", 1_000_000),
            ("2", "5 billion", 1_000_000_000),
        ):
            with self.subTest(right=right):
                result = self.resolve(left, right)

                self.assertEqual(result.status, "resolved")
                self.assertEqual(
                    result.first.value,
                    self.read(left).value * scale,
                )
                self.assertEqual(result.first.scale, scale)
                self.assertTrue(result.first.scale_inherited)
                self.assertFalse(result.second.scale_inherited)

    def test_signed_decimal_and_zero(self):
        for left, right, expected in (
            ("-5", "-2 million", "-5000000"),
            ("-2", "5 million", "-2000000"),
            ("0.00", "2.50 million", "0"),
            ("2.50", "3.75 million", "2500000"),
        ):
            with self.subTest(left=left):
                result = self.resolve(left, right)

                self.assertEqual(result.first.value, Decimal(expected))
                self.assertTrue(result.first.scale_inherited)
                self.assertEqual(result.first.has_decimal, "." in left)

    def test_explicit_scales_preserve_direction(self):
        for left, right in (
            ("500 thousand", "2 million"),
            ("5 million", "2 million"),
            ("2 million", "two million"),
        ):
            with self.subTest(left=left):
                result = self.resolve(left, right)

                self.assertEqual(result.status, "resolved")
                self.assertEqual(result.first, self.read(left))
                self.assertEqual(result.second, self.read(right))

    def test_complex_explicit_endpoints(self):
        result = self.resolve(
            "2 million 500 thousand",
            "3 million 750 thousand",
        )

        self.assertEqual(result.status, "resolved")
        self.assertEqual(result.first.value, Decimal(2_500_000))
        self.assertEqual(result.second.value, Decimal(3_750_000))
        self.assertIsNone(result.first.scale)
        self.assertIsNone(result.second.scale)

    def test_no_reverse_inheritance(self):
        result = self.resolve("2 million", "5")

        self.assertEqual(result.reason, "reverse_scale_inheritance")

    def test_complex_scale_is_not_shared(self):
        for right in (
            "3 million 500 thousand",
            "two hundred and fifty",
        ):
            with self.subTest(right=right):
                result = self.resolve("2", right)

                self.assertEqual(
                    result.reason,
                    "complex_scale_inheritance",
                )

    def test_coefficient_limit(self):
        for left in ("1,000", "-1,000", "500,000"):
            with self.subTest(left=left):
                result = self.resolve(left, "2 million")

                self.assertEqual(
                    result.reason,
                    "coefficient_too_large",
                )

        self.assertEqual(
            self.resolve("-999", "999 thousand").status,
            "resolved",
        )

    def test_non_ascending_inheritance(self):
        for left, right in (
            ("500", "2 million"),
            ("5", "5 million"),
            ("-2", "-5 million"),
        ):
            with self.subTest(left=left):
                result = self.resolve(left, right)

                self.assertEqual(result.status, "ambiguous")
                self.assertEqual(
                    result.reason,
                    "non_ascending_inheritance",
                )

    def test_dash_requires_strict_ascent(self):
        self.assertEqual(
            self.resolve("2", "5 million", is_dash=True).status,
            "resolved",
        )

        for left in ("5 million", "6 million"):
            with self.subTest(left=left):
                result = self.resolve(
                    left,
                    "5 million",
                    is_dash=True,
                )

                self.assertEqual(result.reason, "non_ascending_dash")

    def test_currency_sharing_in_both_directions(self):
        for symbol in ("$", "S$", "£", "€", "¥"):
            with self.subTest(symbol=symbol):
                a = self.resolve(symbol + "2", "5 million")
                b = self.resolve("2", symbol + "5 million")

                for result in (a, b):
                    self.assertEqual(result.first.currency, symbol)
                    self.assertEqual(result.second.currency, symbol)
                    self.assertEqual(
                        result.first.value,
                        Decimal(2_000_000),
                    )

                self.assertTrue(a.second.currency_inherited)
                self.assertFalse(a.first.currency_inherited)
                self.assertTrue(b.first.currency_inherited)
                self.assertFalse(b.second.currency_inherited)

    def test_matching_or_absent_currencies(self):
        for prefix in ("", "$"):
            with self.subTest(prefix=prefix):
                result = self.resolve(
                    prefix + "2 million",
                    prefix + "5 million",
                )

                self.assertEqual(result.status, "resolved")
                self.assertFalse(result.first.currency_inherited)
                self.assertFalse(result.second.currency_inherited)

    def test_conflicting_currencies(self):
        for right in ("£5 million", "S$5 million"):
            with self.subTest(right=right):
                result = self.resolve("$2", right)

                self.assertEqual(
                    result.reason,
                    "incompatible_currencies",
                )
                self.assertEqual(result.first.value, Decimal(2))
                self.assertFalse(result.first.scale_inherited)

    def test_ambiguity_keeps_original_objects(self):
        first = self.read("$500")
        second = self.read("2 million")

        result = resolve_range_endpoints(first, second)

        if result is None:
            self.fail("Expected an ambiguous resolution")

        self.assertEqual(result.status, "ambiguous")
        self.assertIs(result.first, first)
        self.assertIs(result.second, second)
        self.assertIsNone(result.second.currency)

    def test_exclude_ordinary_ranges(self):
        for left, right in (
            ("2", "5"),
            ("two", "five"),
            ("two million", "five million"),
        ):
            with self.subTest(left=left):
                self.assertIsNone(
                    resolve_range_endpoints(
                        self.read(left),
                        self.read(right),
                    )
                )

    def test_prevent_repeated_inheritance(self):
        for left, right in (
            ("2", "5 million"),
            ("$2 million", "5 million"),
        ):
            with self.subTest(left=left):
                result = self.resolve(left, right)

                self.assertEqual(result.status, "resolved")

                self.assertIsNone(
                    resolve_range_endpoints(
                        result.first,
                        result.second,
                    )
                )

    def test_resolved_pair_fits_range_model(self):
        text = "$2 to 5 million"

        first = parse_range_endpoint(
            text,
            TextSpan(0, 2),
        )

        second = parse_range_endpoint(
            text,
            TextSpan(6, len(text)),
        )

        if first is None or second is None:
            self.fail("Expected both endpoints to parse")

        result = resolve_range_endpoints(first, second)

        if result is None:
            self.fail("Expected endpoints to resolve")

        self.assertEqual(result.status, "resolved")
        self.assertEqual(result.first.components, first.components)
        self.assertEqual(
            result.first.components[0].part.multiplier,
            1,
        )
        self.assertEqual(result.first.form, "digits")

        # Verify the original endpoints remain unchanged.
        self.assertEqual(first.value, Decimal(2))
        self.assertIsNone(second.currency)

        pair = MixedNumberRange(
            first=result.first,
            second=result.second,
            connector_span=TextSpan(3, 5),
            format_type="to",
        )

        self.assertEqual(pair.span.extract(text), text)
        self.assertEqual(
            pair.excluded_spans,
            (first.span, second.span),
        )


class TestMixedRangeConnectors(TestCase):
    def valid(
        self,
        text: str,
        span: TextSpan | None = None,
    ) -> MixedNumberRange:
        result = parse_mixed_range(text, span)

        if not isinstance(result, MixedNumberRange):
            self.fail(f"Expected a range for {text!r}, got {result!r}")

        return result

    def ambiguous(self, text: str) -> SpecialNumberExpression:
        result = parse_mixed_range(text)

        if not isinstance(result, SpecialNumberExpression):
            self.fail(f"Expected ambiguity for {text!r}, got {result!r}")

        self.assertEqual(result.kind, "ambiguous")

        return result

    def reject(self, *cases: str):
        for text in cases:
            with self.subTest(text=text):
                self.assertIsNone(parse_mixed_range(text))

    def test_compact_dashes(self):
        for dash in "-‐‑–—":
            with self.subTest(dash=dash):
                text = f"2{dash}5 million"
                result = self.valid(text)

                self.assertEqual(result.format_type, "dash_range")
                self.assertEqual(
                    result.connector_span.extract(text),
                    dash,
                )
                self.assertEqual(
                    result.first.value,
                    Decimal(2_000_000),
                )
                self.assertTrue(result.first.scale_inherited)

    def test_spaced_long_dashes(self):
        for dash in ("–", "—"):
            with self.subTest(dash=dash):
                self.valid(f"2 \t{dash} 5 million")

    def test_spaced_ascii_hyphen(self):
        for gap in (" - ", "- ", " -", "\t-\t"):
            with self.subTest(gap=gap):
                result = self.ambiguous(f"2{gap}5 million")

                self.assertEqual(
                    result.format_type,
                    "range_or_subtraction",
                )

    def test_mathematical_minus(self):
        self.reject(
            "2−5 million",
            "2 million − 5 million",
        )

    def test_arithmetic_around_selected_span(self):
        candidate = "2 million - 5 million"

        for text in (
            candidate + " = -3 million",
            candidate + " + 3 million",
            "10 × " + candidate,
            "(" + candidate + ") / 3",
        ):
            with self.subTest(text=text):
                start = text.index(candidate)
                span = TextSpan(start, start + len(candidate))

                self.assertIsNone(parse_mixed_range(text, span))

    def test_signed_long_dashes(self):
        for text in (
            "-5–-2 million",
            "-5 — 2 million",
            "+2–+5 million",
        ):
            with self.subTest(text=text):
                self.valid(text)

    def test_signed_short_hyphens(self):
        self.reject(
            "-5--2 million",
            "-5-2 million",
            "2--5 million",
            "+2‑5 million",
        )

    def test_written_formats(self):
        for text, expected in (
            ("2 to 5 million", "to"),
            ("from 2 to 5 million", "from_to"),
            ("between 2 and 5 million", "between_and"),
        ):
            with self.subTest(text=text):
                result = self.valid(text)

                self.assertEqual(result.format_type, expected)
                self.assertEqual(result.span.extract(text), text)

    def test_case_and_tabs(self):
        text = "  FrOm\t2  TO\t5 million  "
        result = self.valid(text)

        self.assertEqual(result.span.extract(text), text.strip())
        self.assertEqual(result.connector_span.extract(text), "TO")
        self.assertEqual(result.prefix_span, TextSpan(2, 6))

    def test_signed_written_range(self):
        result = self.valid("between -5 and -2 million")

        self.assertEqual(result.first.value, Decimal(-5_000_000))
        self.assertEqual(result.second.value, Decimal(-2_000_000))

    def test_written_direction(self):
        self.assertEqual(
            self.valid("from 5 million to 2 million").direction,
            "descending",
        )
        self.assertEqual(
            self.valid("2 million to two million").direction,
            "equal",
        )

    def test_non_ascending_dash(self):
        self.ambiguous("5 million–2 million")
        self.ambiguous("5 million–5 million")

    def test_mismatched_prefixes(self):
        self.reject(
            "from 2 and 5 million",
            "between 2 to 5 million",
            "from 2–5 million",
            "between 2–5 million",
        )

    def test_standalone_conjunctions(self):
        self.reject(
            "2 million and 5 million",
            "2 or 5 million",
            "2 through 5 million",
        )

    def test_internal_and_on_both_sides(self):
        text = "between 2 million and fifty and 3 million and twenty"

        result = self.valid(text)

        self.assertEqual(result.first.value, Decimal(2_000_050))
        self.assertEqual(result.second.value, Decimal(3_000_020))

        self.assertEqual(
            result.first.span.extract(text),
            "2 million and fifty",
        )
        self.assertEqual(
            result.second.span.extract(text),
            "3 million and twenty",
        )

    def test_internal_and_before_to(self):
        result = self.valid("2 million and 20 to 3 million and 50")

        self.assertEqual(result.first.value, Decimal(2_000_020))
        self.assertEqual(result.second.value, Decimal(3_000_050))

    def test_complex_dash(self):
        result = self.valid(
            "2 million 500 thousand–3 million 750 thousand"
        )

        self.assertEqual(result.first.value, Decimal(2_500_000))
        self.assertEqual(result.second.value, Decimal(3_750_000))

    def test_mixed_coefficient_forms(self):
        result = self.valid(
            "two million 500 thousand to 3 million"
        )

        self.assertEqual(result.first.value, Decimal(2_500_000))

    def test_hyphenated_cardinal(self):
        for join in (" to ", "–"):
            with self.subTest(join=join):
                result = self.valid(
                    f"twenty-five thousand{join}50 thousand"
                )

                self.assertEqual(
                    result.first.value,
                    Decimal(25_000),
                )

        self.reject("2 thousand and twenty-five")

    def test_compounds_and_identifiers(self):
        self.reject(
            "2-million-dollar",
            "2-5-million-dollar",
            "version-2-5-million",
        )

    def test_malformed_groups(self):
        self.reject(
            "2 million million to 5 million",
            "2 million to",
            "to 5 million",
        )

    def test_chained_ranges(self):
        self.reject(
            "2-5-10 million",
            "2 to 5 to 10 million",
            "2–5–10 million",
        )

    def test_shorter_selected_matches(self):
        for text in (
            "between 2 to 5 million",
            "1 to 2 to 5 million",
            "id_2 to 5 million",
        ):
            with self.subTest(text=text):
                span = TextSpan(text.index("2"), len(text))

                self.assertIsNone(
                    parse_mixed_range(text, span)
                )

        text = "2 million 500 thousand to 3 million 750 thousand"

        for span in (
            TextSpan(text.index("500"), len(text)),
            TextSpan(0, text.index(" 750")),
        ):
            with self.subTest(span=span):
                self.assertIsNone(
                    parse_mixed_range(text, span)
                )

    def test_newlines_and_empty_input(self):
        self.reject(
            "",
            " \t",
            "2\nto 5 million",
            "from 2 to 5\rmillion",
        )

    def test_ordinary_ranges(self):
        self.reject(
            "2 to 5",
            "2–5",
            "two million to five million",
        )

    def test_currency_sharing(self):
        result = self.valid("$2–5 million")

        self.assertTrue(result.first.scale_inherited)
        self.assertTrue(result.second.currency_inherited)
        self.assertEqual(result.second.currency, "$")

    def test_resolution_ambiguities(self):
        for text in (
            "500 to 2 million",
            "2 million to 5",
            "2 to 3 million 500 thousand",
            "$2 million to £5 million",
        ):
            with self.subTest(text=text):
                result = self.ambiguous(text)

                self.assertEqual(result.format_type, "to")
                self.assertEqual(result.span.extract(text), text)

    def test_preserve_original_exclusions(self):
        text = "Between $2 million and $5 million"

        expression = self.valid(text).as_expression()

        self.assertEqual(expression.kind, "range")

        self.assertEqual(
            [
                span.extract(text)
                for span in expression.excluded_spans
            ],
            ["$2 million", "$5 million"],
        )

    def test_selected_occurrence_inside_punctuation(self):
        phrase = "2–5 million"
        text = f"{phrase} previously, now ({phrase})."

        start = text.rindex(phrase)
        span = TextSpan(start, start + len(phrase))

        result = self.valid(text, span)

        self.assertEqual(result.span, span)
        self.assertEqual(result.first.span.start, start)
        self.assertEqual(result.second.span.end, span.end)

    def test_invalid_span(self):
        with self.assertRaises(ValueError):
            parse_mixed_range(
                "2–5 million",
                TextSpan(-1, 4),
            )


class TestMixedRangeScanner(TestCase):
    def found(self, text: str) -> list[str]:
        return [
            item.span.extract(text)
            for item in find_mixed_ranges(text)
        ]

    def test_positions_in_sentences(self):
        for text in (
            "2–5 million people.",
            "It cost 2–5 million.",
            "Now 2–5 million",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    self.found(text),
                    ["2–5 million"],
                )

    def test_parentheses_and_quotes(self):
        self.assertEqual(
            self.found('It was ("2–5 million").'),
            ["2–5 million"],
        )

    def test_multiple_sentences(self):
        text = "From $2 to 5 million. Then between 6 and 8 million."

        self.assertEqual(
            self.found(text),
            [
                "From $2 to 5 million",
                "between 6 and 8 million",
            ],
        )

    def test_list_of_ranges(self):
        text = "2–5 million, 6–8 million and 10–12 million."

        self.assertEqual(
            self.found(text),
            [
                "2–5 million",
                "6–8 million",
                "10–12 million",
            ],
        )

    def test_identical_occurrences(self):
        text = "2–5 million, then 2–5 million."

        first, second = find_mixed_ranges(text)

        self.assertEqual(first.span.start, 0)
        self.assertEqual(second.span.start, text.rindex("2–5"))
        self.assertEqual(
            first.span.extract(text),
            second.span.extract(text),
        )

    def test_internal_and(self):
        phrase = "between 2 million and fifty and 3 million and twenty"

        self.assertEqual(
            self.found(f"Reported {phrase} units."),
            [phrase],
        )

    def test_prefer_complete_endpoints(self):
        phrase = "from 2 million 500 thousand to 3 million 750 thousand"

        self.assertEqual(
            self.found(f"Sales rose {phrase}."),
            [phrase],
        )

    def test_longer_ambiguity_wins(self):
        phrase = "2 to 3 million 500 thousand"
        text = f"The figure was {phrase}."

        item, = find_mixed_ranges(text)

        self.assertIsInstance(item, SpecialNumberExpression)
        self.assertEqual(item.span.extract(text), phrase)

    def test_case_and_tabs(self):
        phrase = "FROM\t2 TO 5 MILLION"

        self.assertEqual(
            self.found(f"Totals rose {phrase}."),
            [phrase],
        )

    def test_compact_hyphen_next_to_scale(self):
        for phrase in (
            "2 million-5 million",
            "2 million-5.5 million",
            "2-S$5 million",
            "$2-five hundred",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(
                    self.found(f"Total {phrase}."),
                    [phrase],
                )

    def test_hyphenated_cardinal(self):
        phrase = "twenty-five thousand to 50 thousand"

        self.assertEqual(
            self.found(f"Total {phrase}."),
            [phrase],
        )

    def test_signed_and_decimal(self):
        text = "Estimates ranged from -2.5 million to 5 million."

        self.assertEqual(
            self.found(text),
            ["from -2.5 million to 5 million"],
        )

    def test_currency_and_scale(self):
        hit, = find_mixed_ranges("It cost $2–5 million.")

        if not isinstance(hit, MixedNumberRange):
            self.fail("Expected a resolved range")

        self.assertEqual(hit.first.value, Decimal(2_000_000))
        self.assertTrue(hit.first.scale_inherited)
        self.assertTrue(hit.second.currency_inherited)
        self.assertEqual(hit.second.currency, "$")

    def test_malformed_then_valid(self):
        text = "2 million million to 5 million. Revised to 3–6 million."

        self.assertEqual(
            self.found(text),
            ["3–6 million"],
        )

    def test_ignore_ordinary_ranges(self):
        self.assertEqual(
            self.found("2–5 years, 10 to 20 days."),
            [],
        )

    def test_no_chains(self):
        for text in (
            "2–5–10 million",
            "2 to 5 to 10 million",
            "2-5-10 million",
            "1 to 3–6 million",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.found(text), [])

    def test_empty_or_unrelated(self):
        for text in (
            "",
            " \t",
            "We flew from Singapore to Japan.",
            "2\nto 5 million",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.found(text), [])

    def test_arithmetic(self):
        self.assertEqual(
            self.found("2 million - 5 million = -3 million."),
            [],
        )

    def test_precomputed_words(self):
        text = "The estimate was between 2 and 5 million."
        words = extract_word_spans(text)

        self.assertEqual(
            find_mixed_ranges(text, words),
            find_mixed_ranges(text),
        )

    def test_long_prose(self):
        text = (
            "We went to work and returned home. " * 500
            + "Total 2–5 million."
        )

        self.assertEqual(
            self.found(text),
            ["2–5 million"],
        )

    def test_endpoint_limit(self):
        text = "2 to " + "one " * 65 + "million. Then 4–6 million."

        self.assertEqual(
            self.found(text),
            ["4–6 million"],
        )

    def test_shared_and_between_ranges(self):
        text = "2 to 5 million and 6 to 8 million."

        self.assertEqual(
            self.found(text),
            ["2 to 5 million", "6 to 8 million"],
        )