"""Inject broken metadata into an otherwise consistent tiny passage."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

from analysis.consistency import check_consistency
from analysis.passage import (
    LinguisticToken, NumberExpression, ProcessedPassage, TextSpan, WrittenWord,
)
from analysis.punctuation import classify_punctuation
from analysis.structure import align_words


class TestConsistency(TestCase):
    def setUp(self):
        self.text = "(Go!)"
        span = TextSpan(0, len(self.text))
        word = TextSpan(1, 3)
        p = ProcessedPassage(
            self.text, (WrittenWord(word, "go", ("go",)),),
            sentences=(span,), paragraphs=(span,),
            tokens=(LinguisticToken(word, "go", "VERB", "VB"),),
            word_kinds=("ordinary",), numerical_analysis=Mock(expressions=()),
            spacy_version="test", model_version="test", linguistic_version="test",
        )
        self.p = classify_punctuation(replace(p, alignments=align_words(p)))

    def test_valid(self):
        check_consistency(self.p, self.text)

    def test_original(self):
        with self.assertRaises(ValueError):
            check_consistency(self.p, "Changed")

    def test_invalid_word_span(self):
        word = replace(self.p.words[0], span=TextSpan(-1, 3))
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, words=(word,)), self.text)

    def test_overlapping_sentences(self):
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, sentences=(TextSpan(0, 3), TextSpan(2, 5))), self.text)

    def test_sentence_crossing_paragraph(self):
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, paragraphs=(TextSpan(0, 4),)), self.text)

    def test_missing_kind(self):
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, word_kinds=()), self.text)

    def test_bad_alignment(self):
        link = self.p.alignments[0]
        for bad in (replace(link, word_index=1), replace(link, token_indices=(-1,)),
                    replace(link, sentence_index=1), replace(link, paragraph_index=1)):
            with self.subTest(link=bad), self.assertRaises(ValueError):
                check_consistency(replace(self.p, alignments=(bad,)), self.text)

    def test_wrong_exclusion(self):
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, word_kinds=("excluded",)), self.text)

    def test_missing_version(self):
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, linguistic_version=""), self.text)

    def test_missing_numerical_analysis(self):
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, numerical_analysis=None), self.text)

    def test_inconsistent_numbers(self):
        n = NumberExpression(TextSpan(1, 3), "digits")
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, numbers=(n,)), self.text)

    def test_overlapping_numbers(self):
        n = NumberExpression(TextSpan(1, 3), "digits")
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, numbers=(n, n),
                                      numerical_analysis=Mock(expressions=(n, n))), self.text)

    def test_bad_mark(self):
        mark = replace(self.p.punctuation[0], span=TextSpan(0, 2))
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, punctuation=(mark,)), self.text)

    def test_missing_pair(self):
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, punctuation_pairs=()), self.text)

    def test_bad_endpoint(self):
        pair = replace(self.p.punctuation_pairs[0], closing=TextSpan(3, 4))
        with self.assertRaises(ValueError):
            check_consistency(replace(self.p, punctuation_pairs=(pair,)), self.text)

    def test_valid_unmatched_pair(self):
        text = "(Go! "
        span = TextSpan(0, 4)
        p = replace(self.p, original_text=text, sentences=(span,), paragraphs=(span,))
        check_consistency(classify_punctuation(p), text)
