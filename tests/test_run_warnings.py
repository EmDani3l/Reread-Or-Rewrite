"""Regression checks for the warnings shown by prepare_run."""

from unittest import TestCase

from analysis.passage import NumberExpression, ProcessedPassage, TextSpan, WrittenWord
from analysis.run_warnings import completed_passage_warnings


class TestCompletedPassageWarnings(TestCase):
    def test_missing_sentence_after_processing(self):
        word = WrittenWord(TextSpan(0, 1), "a", ())
        p = ProcessedPassage("a", (word,), punctuation_version="test")
        warnings = completed_passage_warnings(p, 3)
        self.assertEqual([w.code for w in warnings], ["short", "no_content", "no_sentences"])
        self.assertTrue(all(w.passage_number == 3 for w in warnings))

    def test_incomplete_passage_does_not_warn_about_sentences(self):
        word = WrittenWord(TextSpan(0, 1), "a", ())
        p = ProcessedPassage("a", (word,))
        self.assertNotIn("no_sentences", [w.code for w in completed_passage_warnings(p)])

    def test_mixed_number_and_address(self):
        span = TextSpan(0, 2)
        p = ProcessedPassage(
            "43 a@b.sg", (WrittenWord(span, None, ()), WrittenWord(TextSpan(3, 9), None, ())),
            numbers=(NumberExpression(span, "digits"),),
        )
        self.assertEqual([w.code for w in completed_passage_warnings(p)], ["short", "no_vocabulary"])

    def test_list_number_is_structural(self):
        from analysis.structure import find_list_markers

        text = "1. 43"
        span = TextSpan(3, 5)
        p = ProcessedPassage(
            text, (WrittenWord(TextSpan(0, 1), None, ()), WrittenWord(span, None, ())),
            numbers=(NumberExpression(span, "digits"),), list_markers=find_list_markers(text),
        )
        self.assertEqual([w.code for w in completed_passage_warnings(p)], ["short", "numbers_only"])

    def test_special_expression_coverage(self):
        from unittest.mock import Mock

        span = TextSpan(0, 5)
        p = ProcessedPassage(
            "10:30", (WrittenWord(TextSpan(0, 2), None, ()), WrittenWord(TextSpan(3, 5), None, ())),
            special_numbers=(Mock(span=span, excluded_spans=(span,)),), sentences=(span,), punctuation_version="test",
        )
        self.assertEqual([w.code for w in completed_passage_warnings(p)], ["short", "numbers_only"])
