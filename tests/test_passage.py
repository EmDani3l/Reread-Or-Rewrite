"""Hand-labelled examples for the data structure, before automatic processing."""

from unittest import TestCase

from analysis.passage import NumberExpression, ProcessedPassage, TextSpan, WrittenWord


class TestProcessedPassage(TestCase):
    def test_comparison_views_keep_original_word_positions(self):
        passage = ProcessedPassage(
            original_text="We don’t publish 43 AI-generated reports.",
            words=(
                WrittenWord(TextSpan(0, 2), "we", ()),
                WrittenWord(TextSpan(3, 8), "don't", ("not",), is_contraction=True),
                WrittenWord(TextSpan(9, 16), "publish", ("publish",)),
                WrittenWord(TextSpan(17, 19), None, ()),
                WrittenWord(TextSpan(20, 32), "ai-generated", ("ai", "generated")),
                WrittenWord(TextSpan(33, 40), "reports", ("reports",)),
            ),
            numbers=(NumberExpression(TextSpan(17, 19), "digits"),),
        )

        self.assertEqual(passage.word_count, 6)
        self.assertEqual(
            passage.wording_terms, ("we", "don't", "publish", "ai-generated", "reports")
        )
        self.assertEqual(
            passage.content_terms, ("not", "publish", "ai", "generated", "reports")
        )
        # The user selected "not". Highlight the original contraction.
        matches = [
            word.span.extract(passage.original_text)
            for word in passage.words
            if "not" in word.content_terms
        ]
        self.assertEqual(matches, ["don’t"])

    def test_spelled_number_counts_once_but_occupies_two_words(self):
        passage = ProcessedPassage(
            original_text="Read forty three reports.",
            words=(
                WrittenWord(TextSpan(0, 4), "read", ("read",)),
                WrittenWord(TextSpan(5, 10), None, ()),
                WrittenWord(TextSpan(11, 16), None, ()),
                WrittenWord(TextSpan(17, 24), "reports", ("reports",)),
            ),
            numbers=(NumberExpression(TextSpan(5, 16), "spelled_out"),),
        )

        self.assertEqual(passage.word_count, 4)
        self.assertEqual(len(passage.numbers), 1)
        self.assertEqual(passage.numbers[0].span.extract(passage.original_text), "forty three")
        self.assertEqual(passage.wording_terms, ("read", "reports"))
        self.assertEqual(passage.content_terms, ("read", "reports"))

    def test_repeated_terms_are_kept_for_frequency_counts(self):
        passage = ProcessedPassage(
            original_text="Go go!",
            words=(
                WrittenWord(TextSpan(0, 2), "go", ("go",)),
                WrittenWord(TextSpan(3, 5), "go", ("go",)),
            ),
        )
        self.assertEqual(passage.wording_terms, ("go", "go"))
        self.assertEqual(passage.content_terms, ("go", "go"))


class TestNumberExpression(TestCase):
    def test_kind_defaults_to_integer_for_both_forms(self):
        digits = NumberExpression(TextSpan(0, 2), "digits")
        words = NumberExpression(TextSpan(0, 11), "spelled_out")

        self.assertEqual(digits.kind, "integer")
        self.assertEqual(words.kind, "integer")

    def test_digit_expressions_keep_their_kind_and_original_text(self):
        text = "3.14 25% $1,000.50"
        numbers = (
            NumberExpression(TextSpan(0, 4), "digits", kind="decimal"),
            NumberExpression(TextSpan(5, 8), "digits", kind="percentage"),
            NumberExpression(TextSpan(9, 18), "digits", kind="currency"),
        )

        self.assertEqual(
            [(n.kind, n.span.extract(text)) for n in numbers],
            [("decimal", "3.14"), ("percentage", "25%"), ("currency", "$1,000.50")],
        )