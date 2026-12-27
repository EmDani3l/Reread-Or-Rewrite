"""Phase 3.5.3.5.6.1 tests using hand-labelled numerical expressions."""

from decimal import Decimal
from typing import get_args, get_type_hints
from unittest import TestCase
from unittest.mock import patch

from analysis.mixed_numbers import (
    MixedNumber,
    NumberComponent,
    ParsedComponent,
    can_follow_component,
    component_group_form,
    parse_digit_component,
    parse_digit_scale,
    parse_scale_group,
    scale_multiplier,
    find_mixed_numbers,
    exclude_mixed_overlaps,
)
from analysis.passage import NumberExpression, TextSpan
from analysis.words import extract_word_spans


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


class TestComponentParsing(TestCase):

    def component(self, raw: str) -> ParsedComponent:
        """Parse one component that is expected to be valid."""

        result = parse_digit_component(raw)

        if result is None:
            self.fail(f"Expected a valid component for {raw!r}")

        return result

    def follows(self, first: str, second: str) -> bool:
        """Check whether two components are numerically compatible."""

        return can_follow_component(
            self.component(first),
            self.component(second),
        )

    def test_scaled_component(self):
        parsed = self.component("3 million")

        self.assertEqual(parsed.part.coefficient, Decimal("3"))
        self.assertEqual(parsed.part.multiplier, 1_000_000)
        self.assertEqual(parsed.part.value, Decimal("3000000"))
        self.assertFalse(parsed.is_unscaled)

    def test_unscaled_remainder(self):
        parsed = self.component("250")

        self.assertTrue(parsed.is_unscaled)
        self.assertEqual(parsed.part.value, Decimal("250"))

        self.assertIsNone(parse_digit_scale("250"))

    def test_sign_and_currency(self):
        parsed = self.component("-S$1,250.50 thousand")

        self.assertEqual(parsed.sign, "-")
        self.assertEqual(parsed.currency, "S$")
        self.assertTrue(parsed.has_decimal)

        self.assertEqual(
            parsed.part.coefficient,
            Decimal("1250.50"),
        )

        self.assertEqual(
            parsed.part.value,
            Decimal("1250500"),
        )

    def test_explicit_plus(self):
        self.assertEqual(self.component("+5").sign, "+")
        self.assertIsNone(self.component("5").sign)

    def test_original_offsets(self):
        text = "3 million 500 thousand"

        span = TextSpan(10, len(text))

        parsed = parse_digit_component(text, span)

        if parsed is None:
            self.fail("Expected the second component")

        self.assertEqual(parsed.part.span, span)

        self.assertEqual(
            parsed.part.span.extract(text),
            "500 thousand",
        )

    def test_reject_invalid_candidates(self):
        for raw in (
            "",
            "1,25",
            "10%",
            "5 apples",
            "5\nmillion",
            "2 hundred thousand",
        ):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_digit_component(raw))

    def test_descending_and_skipped_scales(self):
        self.assertTrue(self.follows("3 million", "500 thousand"))
        self.assertTrue(self.follows("2 billion", "5 thousand"))
        self.assertTrue(self.follows("-S$5 thousand", "250"))

    def test_reject_repeated_and_increasing_scales(self):
        self.assertFalse(self.follows("3 million", "5 million"))
        self.assertFalse(self.follows("5 thousand", "2 million"))

    def test_coefficient_limit(self):
        self.assertTrue(
            self.follows("1,500 million", "999 thousand")
        )

        self.assertFalse(
            self.follows("2 million", "1,000 thousand")
        )

    def test_value_limit(self):
        self.assertTrue(self.follows("5 thousand", "9 hundred"))
        self.assertFalse(self.follows("5 thousand", "10 hundred"))

        self.assertTrue(self.follows("2 hundred", "99"))
        self.assertFalse(self.follows("2 hundred", "100"))

    def test_reject_later_signs_and_currencies(self):
        for raw in (
            "+500 thousand",
            "-500 thousand",
            "$500 thousand",
            "S$50",
        ):
            with self.subTest(raw=raw):
                self.assertFalse(self.follows("$3 million", raw))

    def test_decimal_ends_group(self):
        self.assertTrue(
            self.follows("2 million", "500.5 thousand")
        )

        self.assertFalse(
            self.follows("500.5 thousand", "20")
        )

        self.assertFalse(
            self.follows("2.0 million", "500 thousand")
        )

    def test_unscaled_value_ends_group(self):
        self.assertTrue(self.follows("5 thousand", "250"))
        self.assertFalse(self.follows("250", "30"))

    def test_zero_is_standalone_only(self):
        self.assertIsNotNone(parse_digit_scale("0 million"))

        self.assertFalse(
            self.follows("0 million", "500 thousand")
        )

        self.assertFalse(
            self.follows("3 million", "0 thousand")
        )


class TestDescendingScaleGroups(TestCase):

    def read_group(
        self,
        text: str,
        start: int = 0,
    ) -> tuple[MixedNumber, int]:
        """Read a numerical group that is expected to be valid."""

        result = parse_scale_group(
            text,
            extract_word_spans(text),
            start,
        )

        if result is None:
            self.fail(f"Expected a group at word {start} in {text!r}")

        return result

    def test_descending_pairs(self):
        for text, expected in (
            ("3 million 500 thousand", "3500000"),
            ("2 billion 300 million", "2300000000"),
            ("5 thousand 2 hundred", "5200"),
            ("2 billion 5 thousand", "2000005000"),
        ):
            with self.subTest(text=text):
                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal(expected))
                self.assertEqual(number.span.extract(text), text)
                self.assertEqual(index, 4)

    def test_all_four_scales(self):
        text = "2 billion 300 million 450 thousand 2 hundred"

        number, index = self.read_group(text)

        self.assertEqual(number.value, Decimal("2300450200"))
        self.assertEqual(index, 8)

    def test_original_offsets_and_next_word(self):
        text = "About 3 million 500 thousand people arrived."

        number, index = self.read_group(text, 1)

        self.assertEqual(number.span, TextSpan(6, 28))

        self.assertEqual(
            extract_word_spans(text)[index].extract(text),
            "people",
        )

    def test_rejected_pair_can_start_next_group(self):
        text = "3 million 500 thousand 2 million 4 thousand"

        first, index = self.read_group(text)

        self.assertEqual(
            first.span.extract(text),
            "3 million 500 thousand",
        )

        self.assertEqual(index, 4)

        second, end = self.read_group(text, index)

        self.assertEqual(second.value, Decimal("2004000"))
        self.assertEqual(end, 8)

    def test_incompatible_pairs_stay_unread(self):
        for tail in (
            "5 thousand",
            "2 million",
            "10 hundred",
            "0 hundred",
            "+2 hundred",
        ):
            with self.subTest(tail=tail):
                text = "3 thousand " + tail

                number, index = self.read_group(text)

                self.assertEqual(
                    number.span.extract(text),
                    "3 thousand",
                )

                self.assertEqual(index, 2)

    def test_coefficient_limit(self):
        text = "2 million 1,000 thousand"

        number, index = self.read_group(text)

        self.assertEqual(number.value, Decimal("2000000"))
        self.assertEqual(index, 2)

    def test_spaces_and_tabs(self):
        text = "2 MILLION \t 300 thousand"

        number, index = self.read_group(text)

        self.assertEqual(number.value, Decimal("2300000"))
        self.assertEqual(number.span.extract(text), text)
        self.assertEqual(index, 4)

    def test_group_boundaries(self):
        for gap in (", ", "\n", " and ", " + "):
            with self.subTest(gap=gap):
                text = "3 million" + gap + "500 thousand"

                number, index = self.read_group(text)

                self.assertEqual(
                    number.span.extract(text),
                    "3 million",
                )

                self.assertEqual(index, 2)

    def test_signed_currency_and_decimal(self):
        text = "-S$2 million 500.5 thousand 2 hundred"

        number, index = self.read_group(text)

        self.assertEqual(number.value, Decimal("-2500500"))
        self.assertEqual(number.currency, "S$")
        self.assertTrue(number.has_decimal)
        self.assertEqual(index, 4)

    def test_single_pair_matches_simple_parser(self):
        text = "-S$1.25 million"

        number, index = self.read_group(text)

        self.assertEqual(number, parse_digit_scale(text))
        self.assertEqual(index, 2)

    def test_invalid_start(self):
        for text in (
            "",
            "250",
            "5 apples",
            "one million",
            "1,25 million",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    parse_scale_group(
                        text,
                        extract_word_spans(text),
                    )
                )

    def test_long_sum_is_exact(self):
        digits = "12345678901234567890123456789"

        number, _ = self.read_group(
            f"{digits} million 1 thousand"
        )

        self.assertEqual(
            number.value,
            Decimal(digits + "001000"),
        )

    def test_direct_remainders(self):
        for raw, expected in (
            ("5 thousand 250", "5250"),
            ("2 hundred 99", "299"),
            ("1 million 200 thousand 300", "1200300"),
        ):
            with self.subTest(raw=raw):
                number, index = self.read_group(raw)

                self.assertEqual(number.value, Decimal(expected))
                self.assertEqual(number.span.extract(raw), raw)
                self.assertEqual(index, len(extract_word_spans(raw)))

    def test_and_remainders(self):
        for raw, expected in (
            ("2 hundred and 50", "250"),
            ("3 million and 1", "3000001"),
            ("5 thousand AND 99", "5099"),
            ("2 billion 500 million 3 thousand and 25", "2500003025"),
        ):
            with self.subTest(raw=raw):
                number, index = self.read_group(raw)

                self.assertEqual(number.value, Decimal(expected))
                self.assertEqual(number.span.extract(raw), raw)
                self.assertEqual(index, len(extract_word_spans(raw)))

    def test_connector_offsets_and_spacing(self):
        text = "About 2 hundred\tAnD  50 people attended."

        number, index = self.read_group(text, 1)

        self.assertEqual(
            number.span.extract(text),
            "2 hundred\tAnD  50",
        )

        self.assertEqual(index, 5)

        self.assertEqual(
            extract_word_spans(text)[index].extract(text),
            "people",
        )

    def test_rejected_and_stays_unread(self):
        for tail in (
            "and",
            "and 0",
            "and 100",
            "and 500",
            "and 2.5",
            "and 5.0",
        ):
            with self.subTest(tail=tail):
                text = "3 million " + tail

                number, index = self.read_group(text)

                self.assertEqual(
                    number.span.extract(text),
                    "3 million",
                )

                self.assertEqual(index, 2)

    def test_rejected_scale_keeps_its_coefficient(self):
        for gap in (" ", " and "):
            with self.subTest(gap=gap):
                text = "3 million" + gap + "5 million"

                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal("3000000"))
                self.assertEqual(index, 2)

                second, _ = self.read_group(
                    text,
                    3 if gap == " and " else 2,
                )

                self.assertEqual(
                    second.value,
                    Decimal("5000000"),
                )

    def test_remainder_limits(self):
        for raw in (
            "2 hundred 100",
            "5 thousand 1000",
            "5 thousand 0",
            "0 million 5",
        ):
            with self.subTest(raw=raw):
                _, index = self.read_group(raw)

                self.assertEqual(index, 2)

    def test_only_one_remainder(self):
        text = "5 thousand 250 300"

        number, index = self.read_group(text)

        self.assertEqual(number.value, Decimal("5250"))
        self.assertEqual(index, 3)

    def test_signed_currency_total(self):
        number, index = self.read_group(
            "-S$3 million 500 thousand 250"
        )

        self.assertEqual(number.value, Decimal("-3500250"))
        self.assertEqual(number.currency, "S$")
        self.assertEqual(number.as_expression().kind, "currency")
        self.assertEqual(index, 5)

    def test_direct_decimal_remainder(self):
        number, index = self.read_group("5 thousand 25.50")

        self.assertEqual(number.value, Decimal("5025.50"))
        self.assertTrue(number.has_decimal)
        self.assertEqual(index, 3)

    def test_decimal_scale_ends_group(self):
        for raw in (
            "2.0 million 50",
            "1.5 thousand and 25",
        ):
            with self.subTest(raw=raw):
                _, index = self.read_group(raw)

                self.assertEqual(index, 2)

    def test_reject_extra_units_and_signs(self):
        for tail in (
            "+25",
            "-25",
            "$25",
            "25%",
            "and -5",
            "and S$5",
        ):
            with self.subTest(tail=tail):
                _, index = self.read_group("2 hundred " + tail)

                self.assertEqual(index, 2)

    def test_remainder_boundaries(self):
        for gap in (
            ", ",
            "\n",
            ", and ",
            " and\n",
            " and, ",
            " + ",
        ):
            with self.subTest(gap=gap):
                _, index = self.read_group("2 hundred" + gap + "50")

                self.assertEqual(index, 2)

    def check_boundary(self, prefix: str, *tails: str) -> None:
        """Check that grouping stops before each supplied continuation."""

        expected_index = len(extract_word_spans(prefix))

        for tail in tails:
            with self.subTest(tail=tail):
                text = f"{prefix} {tail}"

                number, index = self.read_group(text)

                self.assertEqual(
                    number.span.extract(text),
                    prefix,
                )

                self.assertEqual(index, expected_index)

    def test_fraction_and_ratio_boundaries(self):
        self.check_boundary(
            "5 thousand",
            "1/2",
            "1 / 2",
            "2:3",
            "3 : 4",
            "1⁄4",
        )

    def test_time_boundaries(self):
        self.check_boundary(
            "2 hundred",
            "and 10:30",
            "and 9 PM",
            "8 a.m.",
            "15:30:45",
        )

    def test_date_boundaries(self):
        self.check_boundary(
            "3 million",
            "12/05/2026",
            "12-05-2026",
        )

    def test_range_boundaries(self):
        self.check_boundary(
            "3 million",
            "20–30",
            "20-30",
            "20 - 30",
            "20 to 30",
            "and 5 to 10",
        )

    def test_arithmetic_and_percentage_boundaries(self):
        self.check_boundary(
            "2 hundred",
            "5 + 6",
            "5×6",
            "5 = 6",
            "25 %",
        )

    def test_compound_boundaries(self):
        self.check_boundary(
            "2 million",
            "5-year-old",
            "5‑year-old",
            "5–year-old",
        )

    def test_invalid_scale_does_not_lose_coefficient(self):
        self.check_boundary(
            "3 million 500 thousand",
            "2 million",
            "5 thousand",
        )

        self.check_boundary(
            "5 thousand",
            "25 hundred",
            "1,500 hundred",
        )

    def test_reject_consecutive_scale_words(self):
        for text in (
            "2 hundred thousand",
            "5 million billion",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    parse_scale_group(
                        text,
                        extract_word_spans(text),
                    )
                )

    def test_keep_valid_prefix_before_consecutive_scales(self):
        self.check_boundary(
            "3 million",
            "2 hundred thousand",
        )

    def test_no_restart_inside_fraction_or_time(self):
        for text in (
            "1/2 million",
            "1 : 2 thousand",
            "10:30 million",
        ):
            with self.subTest(text=text):
                words = extract_word_spans(text)

                self.assertIsNone(
                    parse_scale_group(text, words, 1)
                )

    def test_ordinary_text_ends_group(self):
        text = "3 million 500 thousand people attended 200 events."

        number, index = self.read_group(text)

        self.assertEqual(
            number.value,
            Decimal("3500000"),
        )

        self.assertEqual(
            extract_word_spans(text)[index].extract(text),
            "people",
        )

    def test_valid_remainder_before_punctuation(self):
        for ending in (
            ".",
            ", then left",
            ": details",
            " to attend",
            " among others",
        ):
            with self.subTest(ending=ending):
                text = "2 hundred and 50" + ending

                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal("250"))

                self.assertEqual(
                    number.span.extract(text),
                    "2 hundred and 50",
                )

                self.assertEqual(index, 4)

    def test_spelled_remainders_after_and(self):
        for text, expected in (
            ("2 hundred and fifty", "250"),
            ("5 hundred and five", "505"),
            ("1 thousand and twenty", "1020"),
            ("3 million and five", "3000005"),
            ("3 million and seventy-five", "3000075"),
        ):
            with self.subTest(text=text):
                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal(expected))
                self.assertEqual(number.span.extract(text), text)
                self.assertEqual(index, len(extract_word_spans(text)))
                self.assertEqual(number.as_expression().form, "mixed")

    def test_direct_spelled_remainders(self):
        for text, expected in (
            ("3 hundred twenty-five", "325"),
            ("2 million five hundred", "2000500"),
            ("5 thousand two hundred and fifty", "5250"),
        ):
            with self.subTest(text=text):
                number, _ = self.read_group(text)

                self.assertEqual(number.value, Decimal(expected))

    def test_longest_spelled_remainder(self):
        text = "1 thousand nine hundred and ninety nine people"

        number, index = self.read_group(text)

        self.assertEqual(number.value, Decimal("1999"))
        self.assertEqual(index, 7)
        self.assertEqual(
            extract_word_spans(text)[index].extract(text),
            "people",
        )

    def test_spelled_remainder_offsets(self):
        text = "About 2 hundred\tAND  Twenty-One people."

        number, index = self.read_group(text, 1)

        self.assertEqual(number.value, Decimal("221"))
        self.assertEqual(
            number.span.extract(text),
            "2 hundred\tAND  Twenty-One",
        )
        self.assertEqual(index, 5)

    def test_signed_currency_with_spelled_remainder(self):
        text = "-S$3 million 500 thousand and twenty"

        number, index = self.read_group(text)

        self.assertEqual(number.value, Decimal("-3500020"))
        self.assertEqual(number.currency, "S$")
        self.assertEqual(number.as_expression().kind, "currency")
        self.assertEqual(index, len(extract_word_spans(text)))

    def test_spelled_and_limits(self):
        number, _ = self.read_group("2 thousand and ninety-nine")

        self.assertEqual(number.value, Decimal("2099"))

        self.check_boundary(
            "2 thousand",
            "and zero",
            "and one hundred",
            "and five hundred and one",
        )

    def test_spelled_remainder_respects_previous_scale(self):
        self.check_boundary(
            "2 hundred",
            "one hundred",
            "two hundred and fifty",
        )
        self.check_boundary("0 million", "five")

    def test_invalid_spelled_scale_connectors(self):
        self.check_boundary(
            "3 million",
            "and five thousand",
            "and twenty thousand",
        )

    def test_decimal_stops_spelled_remainder(self):
        self.check_boundary(
            "1.5 million",
            "twenty",
            "and fifty",
        )
        self.check_boundary("2.0 thousand", "five")

    def test_spelled_remainder_boundaries(self):
        for gap in (", ", "\n", " and\n", " and, ", " + "):
            with self.subTest(gap=gap):
                text = "2 hundred" + gap + "fifty"

                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal("200"))
                self.assertEqual(index, 2)

    def test_ordinary_words_are_not_skipped(self):
        self.check_boundary(
            "3 million",
            "people and five",
            "and approximately ten",
        )

    def test_preserve_pure_cardinal_classification(self):
        text = "two hundred and fifty"

        self.assertIsNone(
            parse_scale_group(text, extract_word_spans(text))
        )

    def test_spelled_scaled_components(self):
        for text, expected in (
            ("3 million five thousand", "3005000"),
            ("2 million five hundred thousand", "2500000"),
            ("1 billion twenty million", "1020000000"),
            ("3 million nine hundred and ninety nine thousand", "3999000"),
        ):
            with self.subTest(text=text):
                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal(expected))
                self.assertEqual(number.span.extract(text), text)
                self.assertEqual(number.as_expression().form, "mixed")
                self.assertEqual(index, len(extract_word_spans(text)))

    def test_hundred_with_and_without_larger_scale(self):
        short, _ = self.read_group("2 million five hundred")
        long, _ = self.read_group("2 million five hundred thousand")

        self.assertEqual(short.value, Decimal("2000500"))
        self.assertEqual(long.value, Decimal("2500000"))

    def test_internal_and_in_scaled_coefficient(self):
        text = "2 million five hundred and twenty-three thousand"

        number, _ = self.read_group(text)

        self.assertEqual(number.value, Decimal("2523000"))

    def test_multiple_spelled_scales(self):
        text = "1 billion twenty million five thousand"

        number, _ = self.read_group(text)

        self.assertEqual(number.value, Decimal("1020005000"))

    def test_digit_scale_after_spelled_scale(self):
        text = "2 billion three million 500 thousand"

        number, _ = self.read_group(text)

        self.assertEqual(number.value, Decimal("2003500000"))

    def test_remainders_after_spelled_scale(self):
        for ending in ("and twenty", "and 20", "twenty", "20"):
            with self.subTest(ending=ending):
                text = f"3 million five thousand {ending}"

                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal("3005020"))
                self.assertEqual(index, len(extract_word_spans(text)))

    def test_spelled_scale_original_span(self):
        text = "About 2 million\tTwenty-One  THOUSAND people."

        number, index = self.read_group(text, 1)

        self.assertEqual(number.value, Decimal("2021000"))
        self.assertEqual(
            number.span.extract(text),
            "2 million\tTwenty-One  THOUSAND",
        )
        self.assertEqual(
            extract_word_spans(text)[index].extract(text),
            "people",
        )

    def test_spelled_scale_signed_currency(self):
        text = "-S$3 million five thousand and twenty"

        number, _ = self.read_group(text)

        self.assertEqual(number.value, Decimal("-3005020"))
        self.assertEqual(number.currency, "S$")
        self.assertEqual(number.as_expression().kind, "currency")

    def test_repeated_and_ascending_spelled_scales(self):
        self.check_boundary(
            "3 million",
            "five million",
            "five billion",
        )
        self.check_boundary(
            "3 million five thousand",
            "two thousand",
            "two million",
        )

    def test_invalid_spelled_scale_values(self):
        self.check_boundary(
            "3 million",
            "zero thousand",
            "five thousand million",
        )
        self.check_boundary("1.5 million", "five thousand")
        self.check_boundary("0 million", "five thousand")

    def test_spelled_scale_boundaries(self):
        for gap in (", ", "\n", " + "):
            with self.subTest(gap=gap):
                text = "3 million" + gap + "five thousand"

                number, index = self.read_group(text)

                self.assertEqual(number.span.extract(text), "3 million")
                self.assertEqual(index, 2)

    def test_spelled_scale_requires_complete_coefficient(self):
        self.check_boundary(
            "3 million",
            "about five thousand",
            "people five thousand",
        )

    def test_all_word_scales_remain_cardinals(self):
        text = "three million five thousand"

        self.assertIsNone(
            parse_scale_group(text, extract_word_spans(text))
        )

    def test_word_first_hundreds(self):
        for text, expected in (
            ("two hundred and 50", "250"),
            ("two hundred 50", "250"),
            ("one hundred and 1", "101"),
            ("nine hundred 99", "999"),
        ):
            with self.subTest(text=text):
                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal(expected))
                self.assertEqual(number.as_expression().form, "mixed")
                self.assertEqual(index, len(extract_word_spans(text)))

    def test_word_first_digit_remainders(self):
        for text, expected in (
            ("five thousand 300", "5300"),
            ("three million and 5", "3000005"),
            ("one billion 999", "1000000999"),
        ):
            with self.subTest(text=text):
                number, _ = self.read_group(text)

                self.assertEqual(number.value, Decimal(expected))

    def test_word_first_digit_scales(self):
        for text, expected in (
            ("three million 500 thousand", "3500000"),
            ("twenty-five million 600 thousand", "25600000"),
            ("two billion 300 million five thousand", "2300005000"),
        ):
            with self.subTest(text=text):
                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal(expected))
                self.assertEqual(number.span.extract(text), text)
                self.assertEqual(index, len(extract_word_spans(text)))

    def test_hundred_inside_leading_coefficient(self):
        for text, expected in (
            ("two hundred thousand 50", "200050"),
            ("two hundred and fifty thousand 20", "250020"),
            ("nine hundred and ninety nine million 5", "999000005"),
        ):
            with self.subTest(text=text):
                number, _ = self.read_group(text)

                self.assertEqual(number.value, Decimal(expected))

    def test_digit_after_multiple_word_scales(self):
        text = "three million five thousand two hundred and 40"

        number, _ = self.read_group(text)

        self.assertEqual(number.value, Decimal("3005240"))

    def test_word_first_original_span(self):
        text = "About Two hundred\tAND  50 people arrived."

        number, index = self.read_group(text, 1)

        self.assertEqual(number.value, Decimal("250"))
        self.assertEqual(
            number.span.extract(text),
            "Two hundred\tAND  50",
        )
        self.assertEqual(
            extract_word_spans(text)[index].extract(text),
            "people",
        )

    def test_word_first_requires_a_digit(self):
        for text in (
            "two hundred",
            "five thousand and ten",
            "one billion two million",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    parse_scale_group(text, extract_word_spans(text))
                )

    def test_word_first_requires_a_scale(self):
        for text in (
            "twenty 5",
            "five and 6",
            "one 2 thousand",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    parse_scale_group(text, extract_word_spans(text))
                )

    def test_word_first_hundred_limits(self):
        for text in (
            "zero hundred 5",
            "twelve hundred 5",
            "two hundred 100",
            "two hundred and 0",
            "two hundred and 5.5",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    parse_scale_group(text, extract_word_spans(text))
                )

    def test_word_first_invalid_scales(self):
        for text in (
            "three million 5 million",
            "three million 5 billion",
            "three million and 5 thousand",
            "two hundred 50 thousand",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    parse_scale_group(text, extract_word_spans(text))
                )

    def test_word_first_boundaries(self):
        for text in (
            "two hundred, 50",
            "five thousand\n300",
            "two hundred and 10:30",
            "three million 20–30",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    parse_scale_group(text, extract_word_spans(text))
                )

    def test_word_first_valid_prefix_survives_invalid_tail(self):
        self.check_boundary(
            "three million 500 thousand",
            "2 million",
            "4 thousand",
        )

    def test_multiple_form_changes(self):
        for text, expected in (
            (
                "2 billion three million 500 thousand and twenty",
                "2003500020",
            ),
            (
                "two billion 300 million five thousand and 40",
                "2300005040",
            ),
            (
                "1 billion two hundred million 350 thousand and five",
                "1200350005",
            ),
        ):
            with self.subTest(text=text):
                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal(expected))
                self.assertEqual(number.form_changes, 3)
                self.assertEqual(number.as_expression().form, "mixed")
                self.assertEqual(index, len(extract_word_spans(text)))

    def test_four_coefficient_switches(self):
        text = "2 billion three million 500 thousand six hundred and 70"

        number, _ = self.read_group(text)

        self.assertEqual(number.value, Decimal("2003500670"))
        self.assertEqual(number.form_changes, 4)
        self.assertEqual(
            number.coefficient_forms,
            (
                "digits",
                "spelled_out",
                "digits",
                "spelled_out",
                "digits",
            ),
        )

    def test_adjacent_equal_forms(self):
        text = "2 billion 300 million five thousand and twenty"

        number, _ = self.read_group(text)

        self.assertEqual(
            number.coefficient_forms,
            ("digits", "digits", "spelled_out", "spelled_out"),
        )
        self.assertEqual(number.form_changes, 1)

    def test_digit_coefficients_only(self):
        number, _ = self.read_group(
            "3 million 500 thousand and 20"
        )

        self.assertEqual(number.form_changes, 0)
        self.assertEqual(number.as_expression().form, "mixed")

    def test_case_and_hyphen_preservation(self):
        text = "3 MILLION Twenty-Five Thousand and 60"

        number, _ = self.read_group(text)

        self.assertEqual(number.value, Decimal("3025060"))
        self.assertEqual(
            number.component_texts(text),
            ("3 MILLION", "Twenty-Five Thousand", "60"),
        )

    def test_exact_component_separators(self):
        text = "3 million\tfive thousand  AND\t20"

        number, _ = self.read_group(text)

        self.assertEqual(
            number.separators(text),
            ("\t", "  AND\t"),
        )
        self.assertEqual(number.span.extract(text), text)

    def test_internal_and_stays_in_coefficient(self):
        text = "2 million five hundred and twenty thousand and 30"

        number, _ = self.read_group(text)

        self.assertEqual(number.value, Decimal("2520030"))
        self.assertEqual(
            number.component_texts(text),
            (
                "2 million",
                "five hundred and twenty thousand",
                "30",
            ),
        )
        self.assertEqual(number.separators(text), (" ", " and "))

    def test_signed_currency_components(self):
        text = "-S$2 million five hundred thousand and 25"

        number, _ = self.read_group(text)

        self.assertEqual(number.value, Decimal("-2500025"))
        self.assertEqual(number.currency, "S$")
        self.assertEqual(number.components[0].sign, "-")
        self.assertEqual(
            number.component_texts(text)[0],
            "-S$2 million",
        )
        self.assertEqual(number.form_changes, 2)

    def test_simple_scale_keeps_decimal_format(self):
        text = "2.50 million"

        simple = parse_digit_scale(text)

        if simple is None:
            self.fail("Expected a digit-based scaled number")

        grouped, _ = self.read_group(text)

        self.assertEqual(simple.components, grouped.components)
        self.assertEqual(simple.component_texts(text), (text,))
        self.assertTrue(simple.has_decimal)
        self.assertEqual(simple.separators(text), ())
        self.assertEqual(simple.form_changes, 0)

    def test_rebuild_expression_inside_passage(self):
        text = "About two billion  300 million\tfive thousand and 40 people."

        number, index = self.read_group(text, 1)

        parts = number.component_texts(text)
        rebuilt = parts[0]

        for gap, part in zip(number.separators(text), parts[1:]):
            rebuilt += gap + part

        self.assertEqual(
            rebuilt,
            "two billion  300 million\tfive thousand and 40",
        )
        self.assertEqual(rebuilt, number.span.extract(text))
        self.assertEqual(
            extract_word_spans(text)[index].extract(text),
            "people",
        )

    def test_rejected_scale_excluded_from_components(self):
        text = "three million 500 thousand two million"

        number, index = self.read_group(text)

        self.assertEqual(
            number.component_texts(text),
            ("three million", "500 thousand"),
        )
        self.assertEqual(number.form_changes, 1)
        self.assertEqual(
            extract_word_spans(text)[index].extract(text),
            "two",
        )

    def test_same_value_different_formatting(self):
        first, _ = self.read_group(
            "3 million five thousand and 20"
        )
        second, _ = self.read_group(
            "three million 5 thousand and 20"
        )

        self.assertEqual(first.value, second.value)
        self.assertEqual(first.form_changes, 2)
        self.assertEqual(second.form_changes, 1)

    def test_article_before_a_scale(self):
        for text, expected in (
            ("a hundred and 50", "150"),
            ("A thousand 25", "1025"),
            ("a million 500 thousand", "1500000"),
            ("a billion 20 million", "1020000000"),
        ):
            with self.subTest(text=text):
                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal(expected))
                self.assertEqual(
                    number.coefficient_forms[0],
                    "spelled_out",
                )
                self.assertEqual(index, len(extract_word_spans(text)))

    def test_article_in_later_component(self):
        text = "2 million a thousand and 30"

        number, _ = self.read_group(text)

        self.assertEqual(number.value, Decimal("2001030"))
        self.assertEqual(
            number.component_texts(text),
            ("2 million", "a thousand", "30"),
        )
        self.assertEqual(number.form_changes, 2)

    def test_ordinary_article_is_not_a_number(self):
        self.check_boundary(
            "3 million",
            "a book",
            "and a person",
            "a few thousand",
        )

        for text in (
            "a 50",
            "a million",
            "a thousand and five",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    parse_scale_group(text, extract_word_spans(text))
                )

    def test_no_one_does_not_start_a_group(self):
        text = "No one expected 2 million and five visitors."
        words = extract_word_spans(text)

        self.assertIsNone(parse_scale_group(text, words, 1))

        number, index = self.read_group(text, 3)

        self.assertEqual(number.value, Decimal("2000005"))
        self.assertEqual(words[index].extract(text), "visitors")

    def test_one_in_ordinary_phrases(self):
        self.check_boundary(
            "3 million",
            "one another",
            "one by one",
            "and ONE at a time",
        )

    def test_one_as_valid_remainder(self):
        text = "2 hundred and one person"

        number, index = self.read_group(text)

        self.assertEqual(number.value, Decimal("201"))
        self.assertEqual(
            extract_word_spans(text)[index].extract(text),
            "person",
        )

    def test_written_fraction_boundaries(self):
        self.check_boundary(
            "3 million",
            "one half",
            "1 quarter",
            "two thirds",
            "three quarters",
            "five and a half",
        )

    def test_written_percentages_and_times(self):
        self.check_boundary(
            "3 million",
            "and five percent",
            "20 per cent",
            "five o'clock",
            "and 7 o’clock",
        )

    def test_day_month_year_boundaries(self):
        self.check_boundary(
            "3 million",
            "5 May 2026",
            "and 12 September 2025",
            "7 Feb. 2024",
        )

    def test_word_endpoint_boundaries(self):
        self.check_boundary(
            "3 million",
            "five to ten",
            "5 to twenty-five",
            "and five – ten",
            "five to a thousand",
        )

    def test_to_before_ordinary_words(self):
        for ending in ("to charity", "to a charity"):
            with self.subTest(ending=ending):
                text = f"3 million and five {ending}"

                number, index = self.read_group(text)

                self.assertEqual(number.value, Decimal("3000005"))
                self.assertEqual(
                    extract_word_spans(text)[index].extract(text),
                    "to",
                )

    def test_existing_numerical_boundaries(self):
        self.check_boundary(
            "3 million",
            "1/2",
            "10:30",
            "3 PM",
            "20%",
            "20–30",
            "5-year-old",
            "20 + 30",
            "15/04/2026",
        )

    def test_rejection_preserves_previous_components(self):
        text = "2 billion three million 500 thousand and five percent"

        number, index = self.read_group(text)

        self.assertEqual(number.value, Decimal("2003500000"))
        self.assertEqual(
            number.component_texts(text),
            (
                "2 billion",
                "three million",
                "500 thousand",
            ),
        )
        self.assertEqual(number.separators(text), (" ", " "))
        self.assertEqual(number.form_changes, 2)
        self.assertEqual(
            extract_word_spans(text)[index].extract(text),
            "and",
        )

    def test_rejected_digit_leaves_pure_cardinal(self):
        for text in (
            "two hundred and 5 percent",
            "a million 5 May 2026",
        ):
            with self.subTest(text=text):
                self.assertIsNone(
                    parse_scale_group(text, extract_word_spans(text))
                )


class TestComponentGroupForm(TestCase):

    def test_empty_group(self):
        self.assertIsNone(component_group_form([]))

    def test_digit_parser_keeps_default_form(self):
        parsed = parse_digit_component("3 million")

        if parsed is None:
            self.fail("Expected a digit component")

        self.assertEqual(
            parsed.coefficient_form,
            "digits",
        )

        self.assertEqual(
            component_group_form([parsed]),
            "mixed",
        )

    def test_plain_digits(self):
        part = NumberComponent(
            TextSpan(0, 3),
            Decimal("250"),
        )

        digits = ParsedComponent(
            part,
            None,
            None,
            False,
        )

        self.assertEqual(
            component_group_form([digits]),
            "digits",
        )

    def test_spelled_out_remainder(self):
        part = NumberComponent(
            TextSpan(0, 5),
            Decimal("50"),
        )

        words = ParsedComponent(
            part,
            None,
            None,
            False,
            "spelled_out",
        )

        self.assertEqual(
            component_group_form([words]),
            "spelled_out",
        )

    def test_entirely_spelled_out_group(self):
        # two hundred and fifty
        first = NumberComponent(
            TextSpan(0, 11),
            Decimal("2"),
            100,
        )

        last = NumberComponent(
            TextSpan(16, 21),
            Decimal("50"),
        )

        group = [
            ParsedComponent(first, None, None, False, "spelled_out"),
            ParsedComponent(last, None, None, False, "spelled_out"),
        ]

        self.assertEqual(
            component_group_form(group),
            "spelled_out",
        )

    def test_spelled_scale_with_digit_remainder(self):
        # two hundred and 50
        first = NumberComponent(
            TextSpan(0, 11),
            Decimal("2"),
            100,
        )

        last = NumberComponent(
            TextSpan(16, 18),
            Decimal("50"),
        )

        group = [
            ParsedComponent(first, None, None, False, "spelled_out"),
            ParsedComponent(last, None, None, False),
        ]

        self.assertEqual(
            component_group_form(group),
            "mixed",
        )

    def test_digit_scale_with_spelled_remainder(self):
        # 2 hundred and fifty
        first = NumberComponent(
            TextSpan(0, 9),
            Decimal("2"),
            100,
        )

        last = NumberComponent(
            TextSpan(14, 19),
            Decimal("50"),
        )

        group = [
            ParsedComponent(first, None, None, False),
            ParsedComponent(last, None, None, False, "spelled_out"),
        ]

        self.assertEqual(
            component_group_form(group),
            "mixed",
        )

    def test_no_scale_no_group(self):
        # twenty 5
        first = NumberComponent(
            TextSpan(0, 6),
            Decimal("20"),
        )

        last = NumberComponent(
            TextSpan(7, 8),
            Decimal("5"),
        )

        group = [
            ParsedComponent(first, None, None, False, "spelled_out"),
            ParsedComponent(last, None, None, False),
        ]

        self.assertIsNone(component_group_form(group))


class TestFindMixedNumbers(TestCase):
    def test_empty_passage(self):
        for text in ("", "   ", "\t\n", "..."):
            with self.subTest(text=text):
                self.assertEqual(find_mixed_numbers(text), ())

    def test_no_mixed_numbers(self):
        for text in (
            "Ordinary words only.",
            "There were 25 people.",
            "Three million five thousand people attended.",
            "500",
        ):
            with self.subTest(text=text):
                self.assertEqual(find_mixed_numbers(text), ())

    def test_single_match_in_sentence(self):
        text = "Sales reached 2 million five thousand and 20 last year."

        number, = find_mixed_numbers(text)

        self.assertEqual(number.value, Decimal("2005020"))
        self.assertEqual(
            number.span.extract(text),
            "2 million five thousand and 20",
        )

    def test_matches_at_both_ends(self):
        text = "3 million grew to 5 million"

        numbers = find_mixed_numbers(text)

        self.assertEqual(
            [n.span.extract(text) for n in numbers],
            ["3 million", "5 million"],
        )

    def test_multiple_matches_in_reading_order(self):
        text = (
            "Revenue was $2 million five hundred thousand. "
            "We hired three thousand 500 people and served "
            "1.5 million customers."
        )

        numbers = find_mixed_numbers(text)

        self.assertIsInstance(numbers, tuple)
        self.assertEqual(
            [n.value for n in numbers],
            [
                Decimal("2500000"),
                Decimal("3500"),
                Decimal("1500000"),
            ],
        )
        self.assertEqual(numbers[0].currency, "$")
        self.assertTrue(numbers[2].has_decimal)

    def test_no_nested_matches(self):
        text = "2 billion three million 500 thousand and twenty"

        number, = find_mixed_numbers(text)

        self.assertEqual(number.span.extract(text), text)
        self.assertEqual(number.value, Decimal("2003500020"))
        self.assertEqual(number.form_changes, 3)

    def test_resume_at_first_unread_word(self):
        text = "2 million 500 thousand 3 million"

        numbers = find_mixed_numbers(text)

        self.assertEqual(
            [n.span.extract(text) for n in numbers],
            ["2 million 500 thousand", "3 million"],
        )

    def test_repeated_occurrences_keep_offsets(self):
        text = "3 million here and 3 million there."

        first, second = find_mixed_numbers(text)

        self.assertEqual(first.value, second.value)
        self.assertEqual(
            first.span.start,
            text.index("3 million"),
        )
        self.assertEqual(
            second.span.start,
            text.rindex("3 million"),
        )
        self.assertLessEqual(first.span.end, second.span.start)

    def test_resume_after_an_unsuccessful_start(self):
        text = "A few people donated a million 500 thousand."

        number, = find_mixed_numbers(text)

        self.assertEqual(
            number.span.extract(text),
            "a million 500 thousand",
        )
        self.assertEqual(number.value, Decimal("1500000"))

    def test_scanner_retains_formatting(self):
        text = "About 3 MILLION\tTwenty-Five Thousand  AND 60 arrived."

        number, = find_mixed_numbers(text)

        self.assertEqual(
            number.component_texts(text),
            ("3 MILLION", "Twenty-Five Thousand", "60"),
        )
        self.assertEqual(
            number.separators(text),
            ("\t", "  AND "),
        )

    def test_reuse_supplied_word_spans(self):
        text = "We counted two hundred and 50 people."
        words = extract_word_spans(text)

        with patch("analysis.mixed_numbers.extract_word_spans") as extract:
            number, = find_mixed_numbers(text, words)
            extract.assert_not_called()

        self.assertEqual(number.value, Decimal("250"))

    def test_explicit_empty_spans(self):
        self.assertEqual(
            find_mixed_numbers("3 million", ()),
            (),
        )


class TestMixedNumberExclusions(TestCase):
    def span_for(self, text: str, fragment: str) -> TextSpan:
        start = text.index(fragment)

        return TextSpan(start, start + len(fragment))

    def check_matches(
        self,
        text: str,
        expected: list[str],
        *blocked: str,
    ) -> None:
        spans = tuple(
            self.span_for(text, part)
            for part in blocked
        )

        numbers = find_mixed_numbers(
            text,
            excluded_spans=spans,
        )

        self.assertEqual(
            [n.span.extract(text) for n in numbers],
            expected,
        )

    def test_excluded_time_separates_groups(self):
        self.check_matches(
            "2 million 10:30 500 thousand",
            ["2 million", "500 thousand"],
            "10:30",
        )

    def test_exclude_middle_component(self):
        self.check_matches(
            "2 billion three million 500 thousand",
            ["2 billion", "500 thousand"],
            "three million",
        )

    def test_exclude_final_remainder(self):
        self.check_matches(
            "3 million five thousand and 20",
            ["3 million five thousand"],
            "20",
        )

    def test_partial_word_overlap(self):
        text = "3 million and 5 thousand"

        self.check_matches(
            text,
            ["5 thousand"],
            "illi",
        )

        self.check_matches(
            "250 million",
            [],
            "5",
        )

    def test_excluded_whitespace_is_a_boundary(self):
        self.check_matches(
            "2 million  500 thousand",
            ["2 million", "500 thousand"],
            "  ",
        )

    def test_unsorted_overlapping_and_duplicate_spans(self):
        self.check_matches(
            "2 billion 300 million 400 thousand and 50",
            ["2 billion"],
            "400 thousand",
            "million 400",
            "300 million",
            "400 thousand",
        )

    def test_exclusions_at_both_ends(self):
        self.check_matches(
            "3 billion 2 million 5 thousand",
            ["2 million"],
            "3 billion",
            "5 thousand",
        )

    def test_full_passage_excluded(self):
        text = "3 million and 50"

        self.check_matches(text, [], text)

    def test_touching_a_boundary_is_allowed(self):
        self.check_matches(
            "(3 million)",
            ["3 million"],
            "(",
            ")",
        )

    def test_references_and_manual_exclusions(self):
        self.check_matches(
            "2 million https://example.com/5 "
            "3 million sales@example.com 4 million",
            ["2 million", "4 million"],
            "3 million",
        )

    def test_references_with_supplied_words(self):
        text = "https://example.com/2 million and 3 thousand@example.com"

        words = tuple(
            self.span_for(text, part)
            for part in ("2", "million", "and", "3", "thousand")
        )

        self.assertEqual(
            find_mixed_numbers(text, words),
            (),
        )

    def test_only_one_repeated_occurrence_excluded(self):
        text = "3 million here and 3 million there."

        blocked = self.span_for(text, "3 million")

        number, = find_mixed_numbers(
            text,
            excluded_spans=(blocked,),
        )

        self.assertEqual(
            number.span.start,
            text.rindex("3 million"),
        )

    def test_formatting_after_exclusion(self):
        text = "10:30 3 MILLION\tTwenty-Five Thousand  AND 60"

        words = extract_word_spans(text)
        blocked = self.span_for(text, "10:30")

        number, = find_mixed_numbers(
            text,
            words,
            (blocked,),
        )

        self.assertEqual(number.value, Decimal("3025060"))
        self.assertEqual(number.span.start, text.index("3 MILLION"))
        self.assertEqual(
            number.separators(text),
            ("\t", "  AND "),
        )
        self.assertEqual(number.form_changes, 2)

    def test_invalid_exclusions(self):
        text = "3 million"

        for span in (
            TextSpan(-1, 2),
            TextSpan(2, 2),
            TextSpan(4, 2),
            TextSpan(0, len(text) + 1),
        ):
            with self.subTest(span=span):
                with self.assertRaises(ValueError):
                    find_mixed_numbers(
                        text,
                        excluded_spans=(span,),
                    )


class TestMixedNumberBoundaries(TestCase):
    def check_scan(self, text: str, *expected: str) -> None:
        numbers = find_mixed_numbers(text)

        self.assertEqual(
            [number.span.extract(text) for number in numbers],
            list(expected),
        )

    def test_fraction_denominators(self):
        for text in (
            "1/2 million",
            "1 / 2 million",
            "1⁄2 million",
            "1∕2 million",
        ):
            with self.subTest(text=text):
                self.check_scan(text)

    def test_ratios_and_times(self):
        for text in (
            "2:3 million",
            "2 ∶ 3 million",
            "10:30 thousand",
        ):
            with self.subTest(text=text):
                self.check_scan(text)

    def test_date_fragments(self):
        self.check_scan("Recorded on 2026-12-25 million.")
        self.check_scan("Recorded on 25/12/2026 million.")

    def test_shared_scale_dashes(self):
        for text in (
            "2–5 million",
            "$2–5 million",
            "2-5 million",
            "2 – 5 million",
        ):
            with self.subTest(text=text):
                self.check_scan(text)

    def test_shared_scale_written_connectors(self):
        self.check_scan("From 2 to 5 million users.")
        self.check_scan("Between 2 AND 5 million users.")

    def test_explicit_range_endpoints(self):
        for text in (
            "From 2 million to 5 million.",
            "Between 2 million and 5 million.",
            "2 million – 5 million",
        ):
            with self.subTest(text=text):
                self.check_scan(
                    text,
                    "2 million",
                    "5 million",
                )

    def test_ordinary_connectors(self):
        self.check_scan(
            "It rose to 5 million.",
            "5 million",
        )
        self.check_scan(
            "Total: 3 million.",
            "3 million",
        )
        self.check_scan(
            "We counted 2 million and 50.",
            "2 million and 50",
        )

    def test_identifier_fragments(self):
        for text in (
            "report_5 million",
            "v2.3 million",
            "A300 million",
        ):
            with self.subTest(text=text):
                self.check_scan(text)

    def test_punctuation_separates_amounts(self):
        for gap in (", ", ". ", "; ", "\n", "\r\n"):
            with self.subTest(gap=gap):
                self.check_scan(
                    "3 million" + gap + "500 thousand and 20",
                    "3 million",
                    "500 thousand and 20",
                )

    def test_horizontal_whitespace_keeps_one_group(self):
        text = "3 million\t500 thousand  and 20"

        self.check_scan(text, text)

    def test_independent_amount_after_rejected_start(self):
        self.check_scan(
            "Ignore 1/2 million, then count 4 thousand.",
            "4 thousand",
        )

    def test_no_one_before_valid_article(self):
        self.check_scan(
            "No one expected a million 500 thousand visitors.",
            "a million 500 thousand",
        )

    def test_sentence_after_digit(self):
        self.check_scan(
            "The year was 2026. 3 million attended.",
            "3 million",
        )

    def test_exclusion_resets_left_context(self):
        text = "2–5 million"

        numbers = find_mixed_numbers(
            text,
            excluded_spans=(TextSpan(0, 2),),
        )

        self.assertEqual(
            [n.span.extract(text) for n in numbers],
            ["5 million"],
        )

    def test_and_before_an_independent_scale(self):
        self.check_scan(
            "They reported 3 million and 500 thousand.",
            "3 million",
            "500 thousand",
        )

    def test_parentheses_do_not_join_amounts(self):
        self.check_scan(
            "2 million (500 thousand)",
            "2 million",
            "500 thousand",
        )


class TestMixedNumberOverlaps(TestCase):
    def test_longest_group_wins(self):
        text = "2 billion 300 million 500 thousand and 20"
        words = extract_word_spans(text)

        self.assertIsNotNone(parse_scale_group(text, words, 2))
        self.assertIsNotNone(parse_scale_group(text, words, 4))

        number, = find_mixed_numbers(text, words)

        self.assertEqual(number.span.extract(text), text)
        self.assertEqual(number.value, Decimal("2300500020"))

    def test_order_and_non_overlap(self):
        text = "3 million 500 thousand 2 million, then 4 thousand."

        numbers = find_mixed_numbers(text)

        self.assertEqual(
            [n.span.extract(text) for n in numbers],
            [
                "3 million 500 thousand",
                "2 million",
                "4 thousand",
            ],
        )

        for left, right in zip(numbers, numbers[1:]):
            self.assertLessEqual(left.span.end, right.span.start)

    def test_repeated_occurrences_are_distinct(self):
        text = "3 million, 3 million, 3 million."

        numbers = find_mixed_numbers(text)

        self.assertEqual(
            [n.span.start for n in numbers],
            [0, 11, 22],
        )

    def test_decimal_spelling_is_preserved(self):
        text = "2.50 million versus 2.5 million"

        first, second = find_mixed_numbers(text)

        self.assertEqual(first.value, second.value)
        self.assertEqual(
            first.component_texts(text),
            ("2.50 million",),
        )
        self.assertEqual(
            second.component_texts(text),
            ("2.5 million",),
        )

    def test_parser_and_scanner_preserve_components(self):
        text = "About -S$3 MILLION\tTwenty-Five Thousand  AND 60 today."
        words = extract_word_spans(text)

        parsed = parse_scale_group(text, words, 1)

        if parsed is None:
            self.fail("Expected a mixed currency expression")

        direct, next_index = parsed
        scanned, = find_mixed_numbers(text, words)

        self.assertEqual(scanned, direct)
        self.assertEqual(scanned.components, direct.components)
        self.assertEqual(scanned.value, Decimal("-3025060"))
        self.assertEqual(scanned.currency, "S$")
        self.assertEqual(scanned.components[0].sign, "-")
        self.assertEqual(
            scanned.separators(text),
            ("\t", "  AND "),
        )
        self.assertEqual(words[next_index].extract(text), "today")

    def test_equal_values_keep_different_forms(self):
        text = (
            "3 million five thousand and 20 versus "
            "three million 5 thousand and 20"
        )

        first, second = find_mixed_numbers(text)

        self.assertEqual(first.value, second.value)
        self.assertEqual(first.form_changes, 2)
        self.assertEqual(second.form_changes, 1)

    def test_excluded_repeat_keeps_other_formatting(self):
        text = "3 million, 3 MILLION, 3 million"

        start = text.index("3 MILLION")
        blocked = TextSpan(start, start + len("3 MILLION"))

        first, last = find_mixed_numbers(
            text,
            excluded_spans=(blocked,),
        )

        self.assertEqual(first.span.start, 0)
        self.assertEqual(last.span.start, text.rindex("3 million"))

    def test_supplied_word_spans_must_be_ordered(self):
        text = "3 million"
        words = extract_word_spans(text)

        for invalid in (
            words + words,
            words[::-1],
            (TextSpan(0, 3), TextSpan(2, 9)),
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    find_mixed_numbers(text, invalid)

    def test_remove_digit_and_cardinal_components(self):
        text = "3 million five thousand and 20"

        mixed = find_mixed_numbers(text)
        start = text.index("five")

        candidates = (
            NumberExpression(
                TextSpan(0, 1),
                "digits",
            ),
            NumberExpression(
                TextSpan(start, start + len("five thousand")),
                "spelled_out",
            ),
            NumberExpression(
                TextSpan(text.index("20"), len(text)),
                "digits",
            ),
        )

        self.assertEqual(
            exclude_mixed_overlaps(candidates, mixed),
            (),
        )

    def test_keep_independent_repeated_digit(self):
        text = "3 million and later 3"

        mixed = find_mixed_numbers(text)

        inside = NumberExpression(
            TextSpan(0, 1),
            "digits",
        )
        outside = NumberExpression(
            TextSpan(text.rindex("3"), len(text)),
            "digits",
        )

        kept = exclude_mixed_overlaps(
            (inside, outside),
            mixed,
        )

        self.assertEqual(kept, (outside,))

    def test_touching_spans_do_not_overlap(self):
        # Synthetic offsets isolate the two exact boundaries.
        mixed = find_mixed_numbers("X 3 million Y")

        left = NumberExpression(
            TextSpan(0, 2),
            "digits",
        )
        right = NumberExpression(
            TextSpan(11, 13),
            "digits",
        )

        self.assertEqual(
            exclude_mixed_overlaps((left, right), mixed),
            (left, right),
        )

    def test_partial_overlap_removes_whole_candidate(self):
        text = "twenty five million 300 thousand"

        blocked = TextSpan(0, len("twenty"))

        mixed = find_mixed_numbers(
            text,
            excluded_spans=(blocked,),
        )

        self.assertEqual(
            mixed[0].span.extract(text),
            "five million 300 thousand",
        )

        candidate = NumberExpression(
            TextSpan(0, len("twenty five")),
            "spelled_out",
        )

        self.assertEqual(
            exclude_mixed_overlaps((candidate,), mixed),
            (),
        )

    def test_multiple_mixed_numbers_keep_input_order(self):
        text = "7 then 3 million, 5 thousand and later 8"

        mixed = find_mixed_numbers(text)

        candidates = tuple(
            NumberExpression(
                TextSpan(text.index(d), text.index(d) + 1),
                "digits",
            )
            for d in ("8", "5", "3", "7")
        )

        kept = exclude_mixed_overlaps(candidates, mixed)

        self.assertEqual(
            [n.span.extract(text) for n in kept],
            ["8", "7"],
        )

    def test_empty_overlap_inputs(self):
        digit = NumberExpression(
            TextSpan(0, 1),
            "digits",
        )

        self.assertEqual(
            exclude_mixed_overlaps((digit,), ()),
            (digit,),
        )
        self.assertEqual(
            exclude_mixed_overlaps(
                (),
                find_mixed_numbers("3 million"),
            ),
            (),
        )