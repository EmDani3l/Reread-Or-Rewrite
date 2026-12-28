"""Check decisions independently of a particular trained pipeline."""

from unittest import TestCase

from analysis.stopwords import NEGATIONS, POLICY_VERSION, STOP_WORDS, keep_term


class TestStopWords(TestCase):
    def test_negation(self):
        for term in "no not never none neither nor nothing nobody nowhere without".split():
            self.assertIn(term, NEGATIONS)
            self.assertTrue(keep_term(term, "PART"))
        self.assertTrue(NEGATIONS.isdisjoint(STOP_WORDS))

    def test_common_forms(self):
        for term in "a an the have was is are do can should and by of to in".split():
            self.assertFalse(keep_term(term))

    def test_will(self):
        self.assertFalse(keep_term("will", "AUX"))
        self.assertTrue(keep_term("will", "NOUN"))

    def test_lexical_uses(self):
        for term, pos in (("show", "VERB"), ("may", "PROPN"), ("last", "ADJ")):
            self.assertIn(term, STOP_WORDS)
            self.assertTrue(keep_term(term, pos))

    def test_empty_and_unknown(self):
        self.assertFalse(keep_term("", "NOUN"))
        self.assertTrue(keep_term("microservices", "X"))

    def test_versioned_and_immutable(self):
        self.assertTrue(POLICY_VERSION)
        self.assertIsInstance(STOP_WORDS, frozenset)
