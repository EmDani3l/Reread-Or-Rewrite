"""Test classification using explicit grammatical evidence."""

from unittest import TestCase

from analysis.linguistics import classify_word
from analysis.passage import LinguisticToken, TextSpan


def suffix(raw: str, lemma: str, pos: str, tag: str):
    token = LinguisticToken(TextSpan(len(raw) - 2, len(raw)), lemma, pos, tag)
    return classify_word(raw, 0, (token,))


class TestLinguistics(TestCase):
    def test_negatives(self):
        for raw in ("don't", "didn’t", "CAN'T", "won't", "isn't", "shouldn't", "hasn't"):
            info = classify_word(raw, 0, ())
            self.assertEqual(info.kind, "contraction")
            self.assertEqual(info.parts[-1].text, "not")

    def test_cannot(self):
        self.assertEqual(classify_word("cannot", 0, ()).kind, "expanded")

    def test_auxiliaries(self):
        for raw in ("I'm", "you’re", "we've", "they'll", "should've"):
            info = classify_word(raw, 0, ())
            self.assertEqual(info.kind, "contraction")
            self.assertEqual(len(info.parts), 2)

    def test_ambiguous_s(self):
        for lemma in ("be", "have"):
            info = suffix("he's", lemma, "AUX", "VBZ")
            self.assertEqual(info.kind, "contraction")
            self.assertEqual(info.parts[1].text, lemma)

    def test_ambiguous_d(self):
        for lemma in ("would", "have"):
            info = suffix("I'd", lemma, "AUX", "MD")
            self.assertEqual(info.kind, "contraction")
            self.assertEqual(info.parts[1].text, lemma)

    def test_uncertain_pronouns(self):
        for raw in ("he'd", "she's", "it's"):
            self.assertEqual(classify_word(raw, 0, ()).kind, "ambiguous_contraction")

    def test_weak_evidence(self):
        self.assertEqual(suffix("he'd", "'d", "AUX", "MD").kind, "ambiguous_contraction")
        self.assertEqual(classify_word("John's", 0, ()).kind, "unresolved")

    def test_john(self):
        self.assertEqual(suffix("John's", "'s", "PART", "POS").kind, "possessive")
        self.assertEqual(suffix("John's", "have", "AUX", "VBZ").kind, "contraction")

    def test_plural_owner(self):
        noun = LinguisticToken(TextSpan(0, 8), "student", "NOUN", "NNS")
        info = classify_word("students’", 0, (noun,))
        self.assertEqual(info.kind, "possessive")
        self.assertEqual(info.parts[0].token, noun)

    def test_name(self):
        token = LinguisticToken(TextSpan(0, 8), "O'Connor", "PROPN", "NNP")
        self.assertEqual(classify_word("O’Connor", 0, (token,)).kind, "ordinary")

    def test_multiple_apostrophes(self):
        for raw in ("wouldn't've", "I'd've"):
            self.assertEqual(classify_word(raw, 0, ()).kind, "unresolved")

    def test_technical(self):
        for raw in ("GPT-4", "ISO-9001", "COVID-19", "C++", "C#", "O(n-1)", "U.S.A."):
            self.assertEqual(classify_word(raw, 0, ()).kind, "protected")

    def test_hyphens(self):
        for mark in ("-", "‐", "‑"):
            info = classify_word("well" + mark + "known", 0, ())
            self.assertEqual(info.kind, "compound")
            self.assertEqual([p.text for p in info.parts], ["well", "known"])

    def test_source_offsets(self):
        token = LinguisticToken(TextSpan(10, 14), "kid", "NOUN", "NNS")
        info = classify_word("Straße-kids", 3, (token,))
        self.assertEqual(info.parts[1].token, token)

    def test_overlapping_token_not_reused_as_lemma(self):
        token = LinguisticToken(TextSpan(0, 8), "compound", "ADJ", "JJ")
        info = classify_word("red-blue", 0, (token,))
        self.assertEqual([p.token for p in info.parts], [None, None])
