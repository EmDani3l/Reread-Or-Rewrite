"""Contiguity and one-key-per-written-word policy."""

from dataclasses import replace
from typing import Any
from unittest import TestCase

from analysis.comparison_terms import build_comparison_terms
from analysis.descriptive import calculate_passage_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.passage import LinguisticToken
from analysis.structure import align_words

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def passage(*parts, **kwargs):
    return calculate_passage_statistics(prepared(*parts, **kwargs), check=True).discovery


def annotated(raw, lemma, pos="NOUN"):
    p = prepared(raw + " today")
    token = LinguisticToken(p.words[0].span, lemma, pos, "NN")
    p = replace(p, tokens=(token,))
    p = build_comparison_terms(replace(p, alignments=align_words(p)))
    return calculate_passage_statistics(p).discovery.at(2, "normalised").positions


class TestNGrams(TestCase):
    def test_default_lengths(self):
        self.assertEqual(tuple(DiscoveryConfig().lengths), (2, 3, 4, 5))

    def test_supported_range(self):
        p = prepared("a b c d e f g h i j k")
        d = calculate_passage_statistics(p, discovery=DiscoveryConfig(10, 10), check=True).discovery
        self.assertEqual(d.at(10).total, 2)
        with self.assertRaises(ValueError):
            d.at(9)

    def test_invalid_settings(self):
        for bounds in [(1, 5), (5, 4), (2, 11), (True, 3), (2, 4.0)]:
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                DiscoveryConfig(*bounds)

    def test_invalid_view(self):
        invalid: Any = "content"
        with self.assertRaises(ValueError):
            passage("a b").at(2, invalid)

    def test_whitespace(self):
        d = passage("a\tb  c\nd")
        self.assertEqual(d.at(4).positions, {("a", "b", "c", "d"): (0,)})

    def test_sentence_boundary_without_punctuation(self):
        self.assertEqual(passage("red", "blue").at(2).total, 0)

    def test_paragraph_break(self):
        self.assertEqual(passage("red\n\n", "blue").at(2).total, 0)

    def test_list_items(self):
        d = passage("- red rose\n- blue bell")
        self.assertEqual(set(d.at(2).positions), {("red", "rose"), ("blue", "bell")})

    def test_punctuation(self):
        for separator in [", ", "; ", " — ", "... ", " (", "/", " + ", " 🙂 "]:
            with self.subTest(separator=separator):
                self.assertEqual(passage("red" + separator + "blue").at(2).total, 0)

    def test_number_barrier(self):
        d = passage("red 43 blue green", numbers=("43",))
        self.assertEqual(d.at(2).positions, {("blue", "green"): (2,)})

    def test_references(self):
        for ref in ["https://example.org", "help@example.org"]:
            self.assertEqual(passage(f"red {ref} blue").at(2).total, 0)

    def test_stop_words(self):
        d = passage("bird in the sky")
        self.assertIn(("bird", "in", "the", "sky"), d.at(4, "normalised").positions)
        self.assertNotIn(("bird", "sky"), d.at(2, "normalised").positions)

    def test_contractions_and_hyphens(self):
        d = passage("Don’t re‑enter. Don't re-enter.")
        for view in ("wording", "normalised"):
            self.assertEqual(d.at(2, view).positions, {("don't", "re-enter"): (0, 2)})

    def test_spelling(self):
        d = passage("Colour code. Color code.")
        self.assertEqual(d.at(2).distinct, 2)
        self.assertEqual(d.at(2, "normalised").positions, {("color", "code"): (0, 2)})

    def test_accents(self):
        self.assertEqual(passage("café table. cafe table.").at(2, "normalised").distinct, 2)

    def test_protected_form(self):
        self.assertIn(("c++", "today"), annotated("C++", "broken"))

    def test_compound(self):
        self.assertIn(("well-known", "today"), annotated("well-known", "broken"))

    def test_lemma(self):
        self.assertIn(("cat", "today"), annotated("cats", "cat"))
        self.assertIn(("analyze", "today"), annotated("analysed", "analyse", "VERB"))

    def test_proper_noun(self):
        self.assertIn(("paris", "today"), annotated("Paris", "par", "PROPN"))

    def test_unreliable_lemma(self):
        for lemma in ("", "-PRON-", "two words", "123"):
            self.assertIn(("cats", "today"), annotated("cats", lemma))

    def test_same_views_share_storage(self):
        d = passage("bright blue sky")
        self.assertIs(d.wording, d.normalised)
