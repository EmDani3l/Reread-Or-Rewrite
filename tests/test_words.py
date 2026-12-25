"""Word boundaries, original spellings and character offsets for Phase 3.5.1."""

from unittest import TestCase

from analysis.passage import TextSpan
from analysis.references import find_references
from analysis.words import extract_word_spans


class TestWordSpans(TestCase):
    def check_words(self, text: str, expected: list[str]) -> None:
        spans = extract_word_spans(text)
        self.assertEqual([span.extract(text) for span in spans], expected)
        for previous, current in zip(spans, spans[1:]):
            self.assertLessEqual(previous.end, current.start)

    def test_sentence_offsets(self):
        text = "Hello, world! This is a test."
        self.assertEqual(
            extract_word_spans(text),
            (TextSpan(0, 5), TextSpan(7, 12), TextSpan(14, 18),
             TextSpan(19, 21), TextSpan(22, 23), TextSpan(24, 28)),
        )

    def test_repetition_and_line_breaks(self):
        text = "  Cat\tcat\r\n\nCat  "
        self.assertEqual(
            extract_word_spans(text),
            (TextSpan(2, 5), TextSpan(6, 9), TextSpan(12, 15)),
        )

    def test_contractions_and_possessives(self):
        self.check_words(
            "I don't think John’s students' essays shouldn’t count.",
            ["I", "don't", "think", "John’s", "students'", "essays", "shouldn’t", "count"],
        )

    def test_quotes_are_outside_words(self):
        self.check_words("‘cats’ and 'dogs' or “rabbits”", ["cats", "and", "dogs", "or", "rabbits"])

    def test_closing_quote_and_plural_possessive_in_one_sentence(self):
        self.check_words(
            "'these cats' and ‘those dogs’ are the students' pets.",
            ["these", "cats", "and", "those", "dogs", "are", "the", "students'", "pets"],
        )

    def test_hyphens_join_words_but_dashes_separate_them(self):
        self.check_words(
            "state-of-the-art, AI‐generated, well‑known. Hello—world! 10–20",
            ["state-of-the-art", "AI‐generated", "well‑known", "Hello", "world", "10", "20"],
        )

    def test_acronyms_preserve_dots(self):
        self.check_words(
            "Dr. Lee visited the U.S.A. and USA.",
            ["Dr.", "Lee", "visited", "the", "U.S.A.", "and", "USA"],
        )

    def test_technical_terms_and_identifiers(self):
        self.check_words(
            "C++, C#, O(n), O(n log n), CS4225, COVID-19, 3D, 21st, #Singapore.",
            ["C++", "C#", "O(n)", "O(n log n)", "CS4225", "COVID-19", "3D", "21st", "#Singapore"],
        )

    def test_numbers_and_currency(self):
        self.check_words(
            "3.14, $1,000.50, 35.5%, -15 and 1,200.",
            ["3.14", "$1,000.50", "35.5%", "-15", "and", "1,200"],
        )

    def test_spelled_numbers_keep_written_boundaries(self):
        self.check_words("forty-three, forty three, 43", ["forty-three", "forty", "three", "43"])

    def test_reference_positions_and_trailing_punctuation(self):
        text = "Email a+b@example.com or see https://example.com/a?b=43. Thanks!"
        refs = find_references(text)
        spans = extract_word_spans(text, refs)
        self.assertEqual(spans, extract_word_spans(text))
        self.assertEqual(spans[1], refs.emails[0])
        self.assertEqual(spans[4], refs.urls[0])
        self.check_words(
            text, ["Email", "a+b@example.com", "or", "see", "https://example.com/a?b=43", "Thanks"]
        )

    def test_no_words_in_punctuation_or_emoji(self):
        for text in ("", "  \t\n", "…?!", "😂", "1️⃣", "___"):
            with self.subTest(text=text):
                self.check_words(text, [])

    def test_unicode_and_original_spelling(self):
        self.check_words("😂 café cafe\u0301 你好", ["café", "cafe\u0301", "你好"])

    def test_metrics_example(self):
        self.check_words(
            "We don’t publish AI-generated reports.",
            ["We", "don’t", "publish", "AI-generated", "reports"],
        )
        self.check_words(
            "We do not publish AI generated reports.",
            ["We", "do", "not", "publish", "AI", "generated", "reports"],
        )