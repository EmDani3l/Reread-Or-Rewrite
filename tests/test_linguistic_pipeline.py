"""Integration with the installed English pipeline and numerical recognisers."""

from unittest import TestCase
from unittest.mock import patch

from analysis.passage import ProcessedPassage, WrittenWord
from analysis.preprocessing import prepare_passage, preprocess_linguistics, preprocess_structure
from analysis.words import extract_word_spans


class TestLinguisticPipeline(TestCase):
    def test_contraction_and_negation(self):
        a = prepare_passage("We don't agree.")
        b = prepare_passage("We do not agree.")
        self.assertIn("not", a.content_terms)
        self.assertEqual(a.content_terms, b.content_terms)
        self.assertNotEqual(a.wording_terms, b.wording_terms)
        self.assertEqual([w.is_contraction for w in a.words], [False, True, False])

    def test_inflections(self):
        p = prepare_passage("The children ran.")
        self.assertIn("child", p.content_terms)
        self.assertIn("run", p.content_terms)
        self.assertEqual(p.wording_terms, ("the", "children", "ran"))

    def test_spelling_pair(self):
        a = prepare_passage("We like the colour.")
        b = prepare_passage("We like the color.")
        self.assertIn("color", a.content_terms)
        self.assertEqual(a.content_terms, b.content_terms)
        self.assertNotEqual(a.wording_terms, b.wording_terms)

    def test_number_variants(self):
        for form in ("43", "forty-three", "forty three"):
            with self.subTest(form=form):
                p = prepare_passage(f"We reviewed {form} reports.")
                self.assertEqual(p.wording_terms, ("we", "reviewed", "reports"))
                self.assertIn("excluded", p.word_kinds)
                self.assertIn("report", p.content_terms)
                self.assertFalse(any(w.content_terms for w in p.words if w.wording is None))

    def test_references_and_list_markers(self):
        text = "1. Read https://example.com.\n2) Email me@example.com."
        p = prepare_passage(text)
        self.assertEqual(p.wording_terms, ("read", "email"))
        self.assertEqual(p.word_kinds.count("excluded"), 4)
        self.assertEqual(len(p.list_markers), 2)

    def test_numbers_only(self):
        p = prepare_passage("43")
        self.assertEqual((p.wording_terms, p.content_terms), ((), ()))
        self.assertEqual(p.word_count, 1)

    def test_empty(self):
        for text in ("", "\n\t  "):
            p = prepare_passage(text)
            self.assertEqual(p.word_kinds, ())
            self.assertEqual(p.content_terms, ())

    def test_keep_structure_and_numerical_analysis(self):
        text = "Prices rose from $2 to 5 million.\n\nWe wrote 43 reports."
        words = tuple(WrittenWord(s, s.extract(text), ()) for s in extract_word_spans(text))
        original = preprocess_structure(ProcessedPassage(text, words))
        p = preprocess_linguistics(original)
        self.assertIs(p.numerical_analysis, original.numerical_analysis)
        self.assertIs(p.tokens, original.tokens)
        self.assertIs(p.alignments, original.alignments)
        self.assertEqual(p.original_text, text)
        self.assertEqual(p.sentences, original.sentences)
        self.assertEqual(p.paragraphs, original.paragraphs)
        self.assertEqual([w.span for w in p.words], [w.span for w in original.words])

    def test_reuse_parsed_passage(self):
        p = prepare_passage("We wrote a report.")
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            self.assertEqual(preprocess_linguistics(p), p)

    def test_repeated_highlights(self):
        p = prepare_passage("Dogs chase dogs.")
        matches = [w.span for w in p.words if w.wording == "dogs"]
        self.assertEqual([s.start for s in matches], [0, 11])
        self.assertEqual([s.extract(p.original_text) for s in matches], ["Dogs", "dogs"])
        self.assertEqual(len(p.word_kinds), p.word_count)
