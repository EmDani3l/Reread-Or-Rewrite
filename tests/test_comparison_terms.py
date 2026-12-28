"""Comparison behaviour with hand-labelled tokens. No language model required."""

from dataclasses import replace
from unittest import TestCase

from analysis.comparison_terms import build_comparison_terms
from analysis.passage import LinguisticToken, ProcessedPassage, TextSpan, WrittenWord
from analysis.stopwords import POLICY_VERSION
from analysis.structure import align_words
from analysis.words import extract_word_spans


def aligned(text: str, *labels: tuple[str, str, str, str]) -> ProcessedPassage:
    words = tuple(WrittenWord(s, s.extract(text), ()) for s in extract_word_spans(text))
    tokens = []
    cursor = 0
    for form, lemma, pos, tag in labels:
        start = text.index(form, cursor)
        cursor = start + len(form)
        tokens.append(LinguisticToken(TextSpan(start, cursor), lemma, pos, tag))
    passage = ProcessedPassage(text, words, tokens=tuple(tokens))
    return replace(passage, alignments=align_words(passage))


def compare(text: str, *labels: tuple[str, str, str, str]) -> ProcessedPassage:
    return build_comparison_terms(aligned(text, *labels))


class TestComparisonTerms(TestCase):
    def test_irregular_lemmas(self):
        p = compare("Children ran", ("Children", "child", "NOUN", "NNS"),
                    ("ran", "run", "VERB", "VBD"))
        self.assertEqual(p.content_terms, ("child", "run"))
        self.assertEqual(p.wording_terms, ("children", "ran"))

    def test_adjective_adverb(self):
        p = compare("better faster", ("better", "good", "ADJ", "JJR"),
                    ("faster", "fast", "ADV", "RBR"))
        self.assertEqual(p.content_terms, ("good", "fast"))

    def test_auxiliary(self):
        p = compare("were", ("were", "be", "AUX", "VBD"))
        self.assertEqual(p.content_terms, ())
        self.assertEqual(p.wording_terms, ("were",))

    def test_spelling_after_lemma(self):
        p = compare("organisations", ("organisations", "organisation", "NOUN", "NNS"))
        self.assertEqual(p.content_terms, ("organization",))
        self.assertEqual(p.wording_terms, ("organisations",))

    def test_proper_noun(self):
        p = compare("Windows", ("Windows", "window", "PROPN", "NNP"))
        self.assertEqual(p.content_terms, ("windows",))

    def test_missing_or_invalid_lemma(self):
        for lemma in ("", "-PRON-", "two words", "."):
            p = compare("café", ("café", lemma, "NOUN", "NN"))
            self.assertEqual(p.content_terms, ("café",))

    def test_unknown_pos(self):
        self.assertEqual(compare("widgets", ("widgets", "widget", "X", "XX")).content_terms,
                         ("widgets",))

    def test_stop_word_context(self):
        p = compare("will will", ("will", "will", "AUX", "MD"),
                    ("will", "will", "NOUN", "NN"))
        self.assertEqual(p.words[0].content_terms, ())
        self.assertEqual(p.words[1].content_terms, ("will",))

    def test_negative_contraction(self):
        a, b = compare("We don’t agree"), compare("We do not agree")
        self.assertEqual(a.content_terms, ("not", "agree"))
        self.assertEqual(a.content_terms, b.content_terms)
        self.assertNotEqual(a.wording_terms, b.wording_terms)
        self.assertEqual(a.words[1].span.extract(a.original_text), "don’t")
        self.assertTrue(a.words[1].is_contraction)

    def test_cannot_is_expanded_only(self):
        p = compare("cannot can't")
        self.assertEqual(p.content_terms, ("not", "not"))
        self.assertEqual([w.is_contraction for w in p.words], [False, True])

    def test_unresolved(self):
        p = compare("he'd John's I'd've")
        self.assertEqual(p.content_terms, ("he'd", "john's", "i'd've"))
        self.assertEqual([w.is_contraction for w in p.words], [True, False, False])

    def test_confirmed_owner(self):
        p = compare("children's toys", ("children", "child", "NOUN", "NNS"),
                    ("'s", "'s", "PART", "POS"), ("toys", "toy", "NOUN", "NNS"))
        self.assertEqual(p.content_terms, ("child", "toy"))
        self.assertFalse(p.words[0].is_contraction)
        self.assertEqual(p.word_kinds, ("possessive", "ordinary"))

    def test_compound_lemmas(self):
        generated = ("generated", "generate", "VERB", "VBN")
        a = compare("AI-generated", generated)
        b = compare("AI generated", generated)
        self.assertEqual(a.content_terms, ("ai", "generate"))
        self.assertEqual(a.content_terms, b.content_terms)
        self.assertEqual((a.word_count, b.word_count), (1, 2))

    def test_compound_filtering(self):
        self.assertEqual(compare("state-of-the-art").content_terms, ("state", "art"))
        self.assertNotEqual(compare("re-sign").content_terms, compare("resign").content_terms)

    def test_technical_forms(self):
        p = compare("GPT-4 C++ COVID-19 O(n) o(n) U.S.A. USA")
        self.assertEqual(p.content_terms, ("gpt-4", "c++", "covid-19", "O(n)", "o(n)", "usa", "usa"))

    def test_accents(self):
        p = compare("Café cafe Cafe\u0301")
        self.assertEqual(p.content_terms, ("café", "cafe", "café"))

    def test_negation(self):
        self.assertEqual(compare("never without no not").content_terms,
                         ("never", "without", "no", "not"))

    def test_grammar_only(self):
        p = compare("the and of")
        self.assertTrue(p.wording_terms)
        self.assertEqual(p.content_terms, ())

    def test_exclusions_keep_gaps(self):
        p = aligned("read forty-three reports")
        w = replace(p.words[1], wording=None)
        p = replace(p, words=(p.words[0], w, p.words[2]))
        result = build_comparison_terms(p)
        self.assertIs(result.words[1], w)
        self.assertEqual(result.word_kinds[1], "excluded")
        self.assertEqual(result.wording_terms, ("read", "reports"))
        self.assertEqual(result.content_terms, ("read", "reports"))

    def test_preserve_order_and_repetitions(self):
        p = compare("Dog dog DOG")
        self.assertEqual(p.content_terms, ("dog", "dog", "dog"))
        self.assertEqual([w.span.start for w in p.words], [0, 4, 8])

    def test_pure_and_repeatable(self):
        p = aligned("We didn't agree.")
        result = build_comparison_terms(p)
        self.assertEqual(p.word_kinds, ())
        self.assertEqual(result.linguistic_version, POLICY_VERSION)
        self.assertIs(result.tokens, p.tokens)
        self.assertIs(result.alignments, p.alignments)
        self.assertEqual(build_comparison_terms(result), result)

    def test_missing_alignment(self):
        with self.assertRaises(ValueError):
            build_comparison_terms(replace(aligned("word"), alignments=()))

    def test_out_of_order(self):
        p = aligned("first second")
        with self.assertRaises(ValueError):
            build_comparison_terms(replace(p, alignments=p.alignments[::-1]))

    def test_empty(self):
        self.assertEqual(compare("").content_terms, ())
