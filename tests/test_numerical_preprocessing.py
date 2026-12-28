"""Phase 3.5E tests for the complete numerical preprocessing stage."""

from dataclasses import replace
from decimal import Decimal
from unittest import TestCase

from analysis.normalisation import (
    normalise_content_word,
    normalise_word,
)
from analysis.numerical_preprocessing import (
    NumericalAnalysis,
    preprocess_numbers,
)
from analysis.passage import (
    ProcessedPassage,
    TextSpan,
    WrittenWord,
)
from analysis.words import extract_word_spans


def make_passage(text: str) -> ProcessedPassage:
    """Construct a passage before numerical exclusion."""
    words = []

    for span in extract_word_spans(text):
        raw = span.extract(text)

        words.append(
            WrittenWord(
                span,
                normalise_word(raw),
                (normalise_content_word(raw),),
            )
        )

    return ProcessedPassage(text, tuple(words))


class TestNumericalPreprocessing(TestCase):
    def analyse(self, text: str) -> NumericalAnalysis:
        result = preprocess_numbers(make_passage(text))

        if result.numerical_analysis is None:
            self.fail("Expected completed numerical analysis")

        return result.numerical_analysis

    def surfaces(self, text: str) -> list[str]:
        return [
            item.span.extract(text)
            for item in self.analyse(text).expressions
        ]

    def test_empty(self):
        self.assertEqual(self.analyse("").count, 0)

    def test_plain_prose(self):
        original = make_passage("We discussed the reports.")
        result = preprocess_numbers(original)

        self.assertEqual(result.words, original.words)
        self.assertEqual(
            result.numerical_analysis,
            NumericalAnalysis(),
        )

    def test_digit(self):
        item, = self.analyse("Read 43 reports.").ordinary_numbers

        self.assertEqual(item.form, "digits")

    def test_cardinal(self):
        item, = self.analyse(
            "Read forty three reports."
        ).ordinary_numbers

        self.assertEqual(item.form, "spelled_out")

    def test_mixed_components(self):
        item, = self.analyse(
            "2 million 500 thousand"
        ).mixed_numbers

        self.assertEqual(item.value, Decimal(2_500_000))
        self.assertEqual(len(item.components), 2)

    def test_mixed_range_details(self):
        analysis = self.analyse("$2–5 million")
        item, = analysis.mixed_ranges

        self.assertEqual(analysis.count, 1)
        self.assertTrue(item.first.scale_inherited)
        self.assertTrue(item.second.currency_inherited)
        self.assertEqual(item.first.value, Decimal(2_000_000))

    def test_special_formats(self):
        for text, kind in (
            ("12/05/2025", "date"),
            ("10:30 AM", "time"),
            ("1/2", "fraction"),
            ("3:4", "ratio"),
            ("10–20", "range"),
        ):
            with self.subTest(text=text):
                analysis = self.analyse(text)

                self.assertEqual(analysis.count, 1)
                self.assertEqual(
                    analysis.special_numbers[0].kind,
                    kind,
                )

    def test_ambiguous_range(self):
        analysis = self.analyse("500 to 2 million")

        self.assertEqual(analysis.count, 1)
        self.assertEqual(
            analysis.special_numbers[0].kind,
            "ambiguous",
        )
        self.assertEqual(analysis.mixed_ranges, ())

    def test_range_wins_over_shorter_matches(self):
        self.assertEqual(
            self.surfaces("2 to 5 million"),
            ["2 to 5 million"],
        )

    def test_ordinary_range_wins_over_digits(self):
        self.assertEqual(
            self.surfaces("Allow 7 to 9 days."),
            ["7 to 9"],
        )

    def test_repeated_values(self):
        text = "43 reports and 43 files."

        first, second = self.analyse(text).expressions

        self.assertEqual(first.span.start, 0)
        self.assertEqual(second.span.start, text.rindex("43"))

    def test_report_order(self):
        text = (
            "On 12/05/2025 at 10:30 AM, revenue was "
            "between $2 million and $5 million. "
            "Costs were $1.5 million. "
            "Staff rose from 500 to 800 thousand. "
            "The ratio was 3:4. "
            "We reviewed forty three reports."
        )

        self.assertEqual(
            self.surfaces(text),
            [
                "12/05/2025",
                "10:30 AM",
                "between $2 million and $5 million",
                "$1.5 million",
                "from 500 to 800 thousand",
                "3:4",
                "forty three",
            ],
        )

    def test_no_overlaps(self):
        text = (
            "In 2025, costs rose from $2 to 5 million. "
            "Share 1/2."
        )

        items = self.analyse(text).expressions

        self.assertEqual(len(items), 3)

        for first, second in zip(items, items[1:]):
            self.assertLessEqual(
                first.span.end,
                second.span.start,
            )

    def test_legacy_views(self):
        result = preprocess_numbers(
            make_passage("2 million, then $3–5 million.")
        )

        item, = result.numbers
        special, = result.special_numbers

        self.assertEqual(item.form, "mixed")
        self.assertEqual(special.kind, "range")

    def test_counts_and_vocabulary(self):
        for number, count in (
            ("43", 4),
            ("forty-three", 4),
            ("forty three", 5),
        ):
            with self.subTest(number=number):
                result = preprocess_numbers(
                    make_passage(
                        f"We reviewed {number} reports."
                    )
                )

                self.assertEqual(result.word_count, count)

                self.assertEqual(
                    result.wording_terms,
                    ("we", "reviewed", "reports"),
                )

                self.assertEqual(
                    result.content_terms,
                    ("we", "reviewed", "reports"),
                )

    def test_phrase_break(self):
        result = preprocess_numbers(
            make_passage("Read 43 reports.")
        )

        self.assertEqual(
            [word.wording for word in result.words],
            ["read", None, "reports"],
        )

    def test_range_connectors(self):
        result = preprocess_numbers(
            make_passage(
                "Between 2 million and 5 million people."
            )
        )

        self.assertEqual(
            result.wording_terms,
            ("between", "and", "people"),
        )

    def test_internal_and(self):
        result = preprocess_numbers(
            make_passage(
                "Between 2 million and fifty and 3 million."
            )
        )

        self.assertEqual(
            result.wording_terms,
            ("between", "and"),
        )

    def test_ambiguous_connector(self):
        result = preprocess_numbers(
            make_passage("500 to 2 million")
        )

        self.assertEqual(result.wording_terms, ("to",))

    def test_references(self):
        text = (
            "See https://example.com/2025 "
            "or team43@example.org for 7 files."
        )

        result = preprocess_numbers(make_passage(text))

        self.assertEqual(
            result.wording_terms,
            ("see", "or", "for", "files"),
        )
        self.assertEqual(self.surfaces(text), ["7"])

    def test_caller_exclusions(self):
        source = make_passage("43 reports and 52 files.")

        result = preprocess_numbers(
            source,
            excluded_spans=(TextSpan(0, 2),),
        )

        self.assertEqual(
            [
                item.span.extract(source.original_text)
                for item in result.numbers
            ],
            ["52"],
        )
        self.assertEqual(result.words[0], source.words[0])

    def test_identifiers(self):
        source = make_passage("COVID-19 and 3D")

        self.assertEqual(
            preprocess_numbers(source).words,
            source.words,
        )

    def test_preserve_prior_exclusions(self):
        source = make_passage("Read 43 reports.")

        skipped = replace(
            source.words[0],
            wording=None,
            content_terms=(),
        )

        source = replace(
            source,
            words=(skipped, *source.words[1:]),
        )

        self.assertEqual(
            preprocess_numbers(source).wording_terms,
            ("reports",),
        )

    def test_source_and_offsets(self):
        text = "  Café\t43 reports.\nCosts were $2.50 million."

        source = make_passage(text)
        result = preprocess_numbers(source)

        self.assertEqual(result.original_text, text)

        self.assertEqual(
            [word.span for word in result.words],
            [word.span for word in source.words],
        )

    def test_preserve_other_fields(self):
        source = make_passage("Read 43 reports.")
        span = TextSpan(0, len(source.original_text))

        source = replace(
            source,
            sentences=(span,),
            paragraphs=(span,),
        )

        result = preprocess_numbers(source)

        self.assertEqual(result.sentences, source.sentences)
        self.assertEqual(result.paragraphs, source.paragraphs)

    def test_immutable_input(self):
        source = make_passage("Read 43 reports.")
        result = preprocess_numbers(source)

        self.assertIsNone(source.numerical_analysis)
        self.assertEqual(source.words[1].wording, "43")
        self.assertIsNone(result.words[1].wording)

    def test_idempotence(self):
        source = make_passage(
            "In 2025, we spent $2–5 million. See example.org."
        )

        first = preprocess_numbers(source)
        second = preprocess_numbers(first)

        self.assertEqual(first, second)

    def test_no_duplicate_summaries(self):
        source = make_passage(
            "In 2025, we spent 2 million. The ratio was 3:4."
        )

        result = preprocess_numbers(source)
        analysis = result.numerical_analysis

        if analysis is None:
            self.fail("Expected numerical analysis")

        self.assertEqual(analysis.count, 3)

        self.assertEqual(
            len(result.numbers) + len(result.special_numbers),
            3,
        )

    def test_repeated_passage(self):
        text = "We reviewed 43 reports. " * 100

        self.assertEqual(self.analyse(text).count, 100)

    def test_numerical_punctuation(self):
        text = "It cost $1,250.50."

        self.assertEqual(
            self.surfaces(text),
            ["$1,250.50"],
        )