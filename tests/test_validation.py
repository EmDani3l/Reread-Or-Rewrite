"""Phase 3.4 tests. The post-processing cases use hand-labelled passages."""

from unittest import TestCase

from analysis.passage import NumberExpression, ProcessedPassage, TextSpan, WrittenWord
from analysis.references import exclude_references, find_references
from analysis.validation import ValidationLimits, passage_warnings, validate_passage, validate_run
from analysis.numerical_preprocessing import preprocess_numbers
from analysis.words import extract_word_spans


class TestRunValidation(TestCase):
    def test_invalid_run_and_passage_types(self):
        for value in (None, "ab", {"a": "A", "b": "B"}):
            with self.subTest(value=value):
                self.assertEqual(validate_run(value).errors[0].code, "invalid_run")
        result = validate_run([None, 43, "OK"])
        self.assertEqual([e.code for e in result.errors], ["invalid_type", "invalid_type"])

    def test_reports_all_invalid_boxes_using_one_based_numbers(self):
        result = validate_run(["", "Fine.", " \t\n", "🙂!!!", "\u200b\ufeff"])
        self.assertFalse(result.is_valid)
        self.assertEqual(
            [(error.passage_number, error.code) for error in result.errors],
            [(1, "empty"), (3, "empty"), (4, "no_text"), (5, "no_text")],
        )

    def test_symbols_punctuation_and_invisible_input(self):
        for text in ("!!!", "$%#", "🤔", "1️⃣", "\u3164", "\u200d"):
            with self.subTest(text=text):
                self.assertIsNotNone(validate_passage(text))

    def test_short_numeric_and_mixed_language_text_are_allowed(self):
        texts = ["I", "$100.50", "  你好世界! ", "café 🙂", "43", "食物 is good lah"]
        self.assertTrue(validate_run(texts).is_valid)

    def test_passage_count_boundaries(self):
        for count in (0, 1, 2, 6, 7):
            with self.subTest(count=count):
                result = validate_run([str(i) for i in range(count)])
                self.assertEqual(result.is_valid, count in (2, 6))

    def test_per_passage_limit_counts_original_spaces(self):
        self.assertTrue(validate_run(["a" * 50_000, "b"]).is_valid)
        result = validate_run(["a" * 50_000 + " ", "b"])
        self.assertEqual(result.errors[0].code, "too_long")
        self.assertEqual(result.errors[0].passage_number, 1)

    def test_combined_limit_is_a_run_error(self):
        texts = [c * 50_000 for c in "abc"]
        self.assertTrue(validate_run(texts).is_valid)
        result = validate_run(texts + ["d"])
        self.assertEqual(result.errors[0].code, "total_too_long")
        self.assertIsNone(result.errors[0].passage_number)

    def test_configurable_limits_leave_defaults_unchanged(self):
        limits = ValidationLimits(max_passages=3, max_characters=5, max_total_characters=8)
        self.assertTrue(validate_run(["abc", "12345"], limits).is_valid)
        self.assertFalse(validate_run(["abcd", "12345"], limits).is_valid)
        self.assertFalse(validate_run(["a", "b", "c", "d"], limits).is_valid)
        self.assertTrue(validate_run(["a", "b", "c", "d"]).is_valid)

    def test_only_exact_duplicates_warn_and_allow_comparison(self):
        result = validate_run(("Hi", "hi", "Hi ", "Hi", "Hi"))
        self.assertTrue(result.is_valid)
        self.assertEqual([w.passage_number for w in result.warnings], [4, 5])
        self.assertTrue(all("Text 1" in w.message for w in result.warnings))


class TestPassageWarnings(TestCase):
    def test_short_threshold_uses_written_words(self):
        for count in (1, 24, 25):
            words = tuple(
                WrittenWord(TextSpan(i * 4, i * 4 + 3), "cat", ("cat",))
                for i in range(count)
            )
            passage = ProcessedPassage(" ".join(["cat"] * count), words)
            codes = [issue.code for issue in passage_warnings(passage)]
            self.assertEqual(codes, ["short"] if count < 25 else [])

    def test_numerical_text_includes_spelled_out_numbers(self):
        passage = ProcessedPassage(
            "43, forty three",
            (WrittenWord(TextSpan(0, 2), None, ()),
             WrittenWord(TextSpan(4, 9), None, ()),
             WrittenWord(TextSpan(10, 15), None, ())),
            numbers=(NumberExpression(TextSpan(0, 2), "digits"),
                     NumberExpression(TextSpan(4, 15), "spelled_out")),
        )
        warnings = passage_warnings(passage, 2)
        self.assertEqual([w.code for w in warnings], ["short", "numbers_only"])
        self.assertTrue(all(w.passage_number == 2 for w in warnings))

    def test_stop_words_still_have_wording_scores(self):
        passage = ProcessedPassage("The", (WrittenWord(TextSpan(0, 3), "the", ()),))
        self.assertEqual([w.code for w in passage_warnings(passage)], ["short", "no_content"])


class TestReferences(TestCase):
    def test_address_boundaries_and_counts(self):
        text = "See (https://example.org/a), www.example.sg or help+me@example.com."
        refs = find_references(text)
        self.assertEqual([s.extract(text) for s in refs.urls],
                         ["https://example.org/a", "www.example.sg"])
        self.assertEqual([s.extract(text) for s in refs.emails], ["help+me@example.com"])

    def test_exclusion_preserves_original_and_phrase_breaks(self):
        text = "Read x.org and a@b.sg now"
        words = tuple(
            WrittenWord(TextSpan(i, j), text[i:j].lower(), (text[i:j].lower(),))
            for i, j in [(0, 4), (5, 6), (7, 10), (11, 14), (15, 21), (22, 25)]
        )
        original = ProcessedPassage(text, words)
        filtered = exclude_references(original, find_references(text))
        self.assertEqual(filtered.wording_terms, ("read", "and", "now"))
        self.assertEqual(filtered.content_terms, ("read", "and", "now"))
        self.assertEqual(filtered.original_text, text)
        self.assertIsNone(filtered.words[1].wording)
        self.assertEqual(original.words[1].wording, "x")

    def test_email_only_is_not_a_number(self):
        text = "a@b.sg"
        passage = ProcessedPassage(text, (WrittenWord(TextSpan(0, 6), text, (text,)),))
        filtered = exclude_references(passage, find_references(text))
        self.assertEqual([w.code for w in passage_warnings(filtered)], ["short", "no_vocabulary"])


class TestNumericalWarnings(TestCase):
    def codes(self, text: str) -> list[str]:
        words = tuple(
            WrittenWord(
                span,
                span.extract(text).casefold(),
                (),
            )
            for span in extract_word_spans(text)
        )

        passage = preprocess_numbers(
            ProcessedPassage(text, words)
        )

        return [
            issue.code
            for issue in passage_warnings(passage)
        ]

    def test_simple_numbers(self):
        for text in ("43", "forty-three", "forty three"):
            with self.subTest(text=text):
                self.assertEqual(
                    self.codes(text),
                    ["short", "numbers_only"],
                )

    def test_special_numbers(self):
        for text in (
            "12/05/2025",
            "10:30 AM",
            "1/2",
            "3:4",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    self.codes(text),
                    ["short", "numbers_only"],
                )

    def test_mixed_numbers(self):
        for text in ("2 million", "$2.50", "2–5 million"):
            with self.subTest(text=text):
                self.assertEqual(
                    self.codes(text),
                    ["short", "numbers_only"],
                )

    def test_retained_connector_words(self):
        self.assertEqual(
            self.codes("Between 2 million and 5 million"),
            ["short", "no_content"],
        )

    def test_reference_only(self):
        self.assertEqual(
            self.codes("team43@example.org"),
            ["short", "no_vocabulary"],
        )

    def test_reference_and_number(self):
        self.assertEqual(
            self.codes("team43@example.org 52"),
            ["short", "no_vocabulary"],
        )
