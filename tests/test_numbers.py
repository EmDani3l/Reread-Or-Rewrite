"""Tests for digit expressions and English cardinal number components."""

from unittest import TestCase

from analysis.numbers import (
    _NumberPart,
    _can_join,
    _classify_number_part,
    _parse_below_100,
    _parse_below_1000,
    _parse_cardinal,
    _prepare_number_groups,
    find_digit_expressions,
    find_spelled_out_expressions,
)
from analysis.passage import NumberExpression, TextSpan
from analysis.words import extract_word_spans
from analysis.numbers import parse_cardinal_value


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


class TestNumberGroups(TestCase):
    def group_texts(self, text: str) -> list[str]:
        spans = extract_word_spans(text)
        groups = _prepare_number_groups(text, spans)
        results = []
        for group in groups:
            first = spans[group.start]
            last = spans[group.start + len(group.parts) - 1]
            results.append(text[first.start:last.end])
        return results

    def test_spaces_and_tabs_preserve_original_text(self):
        text = "Read Twenty  \t three books."
        self.assertEqual(self.group_texts(text), ["Twenty  \t three"])

    def test_punctuation_and_line_breaks_split_groups(self):
        for gap in (", ", ". ", "; ", " / ", "—", "\n", "\r\n", "\u00a0"):
            with self.subTest(gap=gap):
                self.assertEqual(self.group_texts(f"twenty{gap}three"), ["twenty", "three"])

    def test_empty_gap_cannot_join(self):
        self.assertFalse(_can_join("twentythree", TextSpan(0, 6), TextSpan(6, 11)))

    def test_ordinary_words_and_digits_split_groups(self):
        text = "two books three 43 four"
        self.assertEqual(self.group_texts(text), ["two", "three", "four"])

    def test_original_word_indices_and_categories(self):
        text = "Read a hundred and forty-three pages, then five."
        spans = extract_word_spans(text)
        groups = _prepare_number_groups(text, spans)
        self.assertEqual([group.start for group in groups], [1, 7])
        self.assertEqual(
            [part.category for part in groups[0].parts],
            ["article", "hundred", "connector", "compound"],
        )
        self.assertEqual(groups[1].parts, (_NumberPart("unit", 5),))

    def test_candidate_group_can_contain_multiple_numbers(self):
        self.assertEqual(self.group_texts("five and six"), ["five and six"])
        self.assertEqual(self.group_texts("three four"), ["three four"])

    def test_zero_and_final_group_are_kept(self):
        self.assertEqual(self.group_texts("zero, zero"), ["zero", "zero"])

    def test_no_candidates(self):
        for text in ("", "ordinary words", "43", "https://example.org/one"):
            with self.subTest(text=text):
                self.assertEqual(self.group_texts(text), [])


class TestParseBelow100(TestCase):
    def group_parts(self, text: str) -> tuple[_NumberPart, ...]:
        groups = _prepare_number_groups(text, extract_word_spans(text))
        self.assertEqual(len(groups), 1)
        return groups[0].parts

    def test_single_word_numbers(self):
        for word in ("zero", "one", "nine", "ten", "nineteen", "twenty", "ninety"):
            with self.subTest(word=word):
                self.assertEqual(_parse_below_100(self.group_parts(word), 0), 1)

    def test_hyphenated_number_uses_one_part(self):
        parts = self.group_parts("forty-three five")
        self.assertEqual(_parse_below_100(parts, 0), 1)

    def test_all_separated_tens_and_units(self):
        tens = "twenty thirty forty fifty sixty seventy eighty ninety".split()
        units = "one two three four five six seven eight nine".split()
        for left in tens:
            for right in units:
                text = f"{left} {right}"
                with self.subTest(text=text):
                    self.assertEqual(_parse_below_100(self.group_parts(text), 0), 2)

    def test_other_pairs_stay_separate(self):
        for text in ("five six", "ten three", "twenty zero", "forty fifty", "five and six"):
            with self.subTest(text=text):
                self.assertEqual(_parse_below_100(self.group_parts(text), 0), 1)

    def test_non_numeric_starts(self):
        for word in ("a", "and", "hundred", "thousand", "million", "billion"):
            with self.subTest(word=word):
                self.assertIsNone(_parse_below_100(self.group_parts(word), 0))

    def test_invalid_positions(self):
        parts = self.group_parts("seven")
        self.assertIsNone(_parse_below_100((), 0))
        self.assertIsNone(_parse_below_100(parts, -1))
        self.assertIsNone(_parse_below_100(parts, len(parts)))

    def test_resume_inside_a_group(self):
        parts = self.group_parts("five twenty three six")
        self.assertEqual(_parse_below_100(parts, 0), 1)
        self.assertEqual(_parse_below_100(parts, 1), 3)
        self.assertEqual(_parse_below_100(parts, 3), 4)

    def test_comma_blocks_a_two_word_number(self):
        text = "Read twenty, three."
        groups = _prepare_number_groups(text, extract_word_spans(text))
        self.assertEqual([_parse_below_100(g.parts, 0) for g in groups], [1, 1])


class TestParseBelow1000(TestCase):
    def check_end(self, text: str, expected: int | None, start: int = 0) -> None:
        groups = _prepare_number_groups(text, extract_word_spans(text))
        self.assertEqual(len(groups), 1)
        self.assertEqual(_parse_below_1000(groups[0].parts, start), expected, text)

    def test_smaller_numbers_still_work(self):
        self.check_end("zero", 1)
        self.check_end("fifteen", 1)
        self.check_end("forty three", 2)
        self.check_end("ninety-nine", 1)

    def test_hundreds_multipliers(self):
        for word in "a one two three four five six seven eight nine".split():
            with self.subTest(word=word):
                self.check_end(f"{word} hundred", 2)

    def test_remainder_with_and_without_connector(self):
        self.check_end("two hundred five", 3)
        self.check_end("two hundred and five", 4)
        self.check_end("a hundred and nineteen", 4)
        self.check_end("three hundred forty three", 4)
        self.check_end("nine hundred and ninety-nine", 4)
        self.check_end("nine hundred and ninety nine", 5)

    def test_invalid_remainders_leave_connector_outside(self):
        self.check_end("one hundred and", 2)
        self.check_end("one hundred and zero", 2)
        self.check_end("one hundred zero", 2)
        self.check_end("one hundred and and five", 2)

    def test_separate_hundreds(self):
        text = "one hundred and five hundred"
        self.check_end(text, 2)
        self.check_end(text, 5, start=3)
        self.check_end("two hundred three hundred", 2)

    def test_stop_before_larger_scales(self):
        self.check_end("one hundred and five thousand", 4)
        self.check_end("six hundred million", 2)
        self.check_end("two billion", 1)

    def test_unsupported_multipliers_and_starts(self):
        self.check_end("twelve hundred", 1)
        self.check_end("zero hundred", 1)
        self.check_end("hundred five", None)
        self.check_end("a thousand", None)
        self.check_end("and five", None)

    def test_start_inside_group(self):
        self.check_end("five and a hundred and twenty three six", 7, start=2)

    def test_invalid_positions(self):
        self.assertIsNone(_parse_below_1000((), 0))
        self.check_end("one hundred", None, start=-1)
        self.check_end("one hundred", None, start=2)


class TestParseCardinal(TestCase):
    def check_end(self, text: str, expected: int | None, start: int = 0) -> None:
        groups = _prepare_number_groups(text, extract_word_spans(text))
        self.assertEqual(len(groups), 1)
        self.assertEqual(_parse_cardinal(groups[0].parts, start), expected, text)

    def test_smaller_numbers(self):
        self.check_end("zero", 1)
        self.check_end("forty three", 2)
        self.check_end("a hundred and five", 4)
        self.check_end("one hundred and five hundred", 2)

    def test_each_scale_and_article(self):
        for scale in ("thousand", "million", "billion"):
            with self.subTest(scale=scale):
                self.check_end(f"two {scale}", 2)
                self.check_end(f"a {scale}", 2)
                self.check_end(f"a hundred {scale}", 3)
                self.check_end(f"one hundred and five {scale}", 5)

    def test_descending_and_skipped_scales(self):
        self.check_end("two billion three million four thousand five", 7)
        self.check_end("one billion five thousand", 4)
        self.check_end("two million three hundred thousand", 5)
        self.check_end("five thousand six hundred and twelve", 6)

    def test_maximum_supported_cardinal(self):
        group = "nine hundred and ninety-nine"
        text = f"{group} billion {group} million {group} thousand {group}"
        self.check_end(text, 19)

    def test_final_connector(self):
        self.check_end("one million and five", 4)
        self.check_end("two thousand and twenty-six", 4)
        self.check_end("a billion and ninety nine", 5)

    def test_connector_requires_a_valid_remainder(self):
        self.check_end("one thousand and", 2)
        self.check_end("one thousand and zero", 2)
        self.check_end("one thousand and five hundred", 2)
        self.check_end("one million and two thousand", 2)

    def test_repeated_and_increasing_scales(self):
        for text in ("five thousand two million", "one million two million"):
            with self.subTest(text=text):
                self.check_end(text, 2)
                self.check_end(text, 4, start=2)

    def test_rejected_scale_preserves_the_whole_next_group(self):
        text = "one thousand two hundred million"
        self.check_end(text, 2)
        self.check_end(text, 5, start=2)

    def test_separate_numbers_with_connector(self):
        text = "one thousand and two thousand"
        self.check_end(text, 2)
        self.check_end(text, 5, start=3)

    def test_zero_and_missing_multipliers(self):
        self.check_end("zero million", 1)
        self.check_end("one thousand zero", 2)
        self.check_end("one million million", 2)
        for word in ("a", "and", "hundred", "thousand", "million", "billion"):
            self.check_end(word, None)

    def test_invalid_positions(self):
        self.assertIsNone(_parse_cardinal((), 0))
        self.check_end("a million", None, start=-1)
        self.check_end("a million", None, start=2)


class TestSpelledOutExpressions(TestCase):
    def check_numbers(self, text: str, expected: list[str]) -> None:
        numbers = find_spelled_out_expressions(text)
        self.assertEqual([n.span.extract(text) for n in numbers], expected)
        for number in numbers:
            self.assertEqual(number.form, "spelled_out")
            self.assertEqual(number.kind, "integer")

    def test_full_passage(self):
        text = (
            "No one expected the company to sell two million three hundred thousand "
            "products within its first three years. However, it had already sold "
            "five hundred thousand within six months."
        )
        self.check_numbers(
            text,
            ["two million three hundred thousand", "three", "five hundred thousand", "six"],
        )

    def test_multiple_numbers_in_one_group(self):
        self.check_numbers("I saw five twenty three six.", ["five", "twenty three", "six"])

    def test_resume_after_rejected_scale(self):
        self.check_numbers("five thousand two million", ["five thousand", "two million"])

    def test_connectors_between_numbers(self):
        self.check_numbers(
            "one hundred and five hundred",
            ["one hundred", "five hundred"],
        )
        self.check_numbers("a thousand and five", ["a thousand and five"])

    def test_no_one_is_excluded(self):
        self.check_numbers("No one saw five. NO\tONE saw six.", ["five", "six"])
        self.check_numbers("no  one and two", ["two"])

    def test_no_does_not_hide_a_longer_number(self):
        self.check_numbers("No one hundred dollar notes.", ["one hundred"])
        self.check_numbers("No one thousand tickets.", ["one thousand"])

    def test_punctuation_and_line_breaks_block_the_exception(self):
        for gap in (", ", ". ", "\n", "\r\n"):
            with self.subTest(gap=gap):
                self.check_numbers(f"No{gap}One arrived.", ["One"])

    def test_standalone_one_and_zero(self):
        self.check_numbers("One apple, one pear and zero oranges.", ["One", "one", "zero"])

    def test_repeated_numbers_have_distinct_positions(self):
        text = "Two, two and two."
        self.assertEqual(
            find_spelled_out_expressions(text),
            (
                NumberExpression(TextSpan(0, 3), "spelled_out"),
                NumberExpression(TextSpan(5, 8), "spelled_out"),
                NumberExpression(TextSpan(13, 16), "spelled_out"),
            ),
        )

    def test_preserve_original_formatting(self):
        text = "Read TWENTY  \t three, then Forty\u2011Five."
        self.check_numbers(text, ["TWENTY  \t three", "Forty\u2011Five"])

    def test_ignore_digits_and_references(self):
        text = "Email one@example.com or visit https://example.org/two for 43 or three."
        self.check_numbers(text, ["three"])

    def test_no_matches(self):
        for text in ("", "No one.", "a book and a pen", "hundred million", "43", "first"):
            with self.subTest(text=text):
                self.assertEqual(find_spelled_out_expressions(text), ())


class TestCardinalValue(TestCase):

    def test_zero_and_hyphenated_numbers(self):
        self.assertEqual(
            parse_cardinal_value("zero"),
            0,
        )

        self.assertEqual(
            parse_cardinal_value("Forty-three"),
            43,
        )

    def test_hundreds_and_connectors(self):
        self.assertEqual(
            parse_cardinal_value("a hundred"),
            100,
        )

        self.assertEqual(
            parse_cardinal_value("two hundred and fifty"),
            250,
        )

    def test_compound_coefficient(self):
        self.assertEqual(
            parse_cardinal_value("two hundred and fifty thousand"),
            250_000,
        )

    def test_multiple_scales(self):
        text = "two billion three hundred million five thousand and twenty"

        self.assertEqual(
            parse_cardinal_value(text),
            2_300_005_020,
        )

    def test_reject_partial_matches(self):
        for text in (
            "",
            "no one",
            "about five",
            "five people",
            "five and ten",
        ):
            with self.subTest(text=text):
                self.assertIsNone(parse_cardinal_value(text))

    def test_reject_digits_and_mixed_input(self):
        for text in (
            "25",
            "2 hundred",
            "two hundred and 50",
        ):
            with self.subTest(text=text):
                self.assertIsNone(parse_cardinal_value(text))