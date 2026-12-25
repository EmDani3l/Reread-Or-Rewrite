"""Checks for Phase 3.5.2 using the same source spans as the extractor."""

from unittest import TestCase

from analysis.normalisation import (
    BRITISH_TO_AMERICAN,
    compare_spellings,
    normalise_content_word,
    normalise_word,
    spelling_summary,
)
from analysis.words import extract_word_spans


class TestWordNormalisation(TestCase):
    def test_casefold_handles_more_than_lowercase(self):
        self.assertEqual(normalise_word("HeLLo"), "hello")
        self.assertEqual(normalise_word("Straße"), normalise_word("STRASSE"))

    def test_accent_encoding_and_accent_preservation(self):
        for view in (normalise_word, normalise_content_word):
            self.assertEqual(view("CAFE\u0301"), "café")
            self.assertNotEqual(view("café"), view("cafe"))
            self.assertNotEqual(view("résumé"), view("resume"))

    def test_equivalent_apostrophes_survive_extraction(self):
        text = "DON'T don’t don‘t donʼt"
        spans = extract_word_spans(text)
        self.assertEqual([normalise_word(s.extract(text)) for s in spans], ["don't"] * 4)
        self.assertEqual(normalise_word("Students’"), "students'")

    def test_hyphen_variants_and_dashes(self):
        text = "AI-generated AI‐generated AI‑generated Hello—world"
        words = [normalise_word(s.extract(text)) for s in extract_word_spans(text)]
        self.assertEqual(words, ["ai-generated"] * 3 + ["hello", "world"])
        self.assertEqual(normalise_word("–"), "–")
        self.assertEqual(normalise_word("−"), "−")

    def test_original_offsets_survive_length_changes(self):
        text = "Straße cafe\u0301 COLOUR"
        spans = extract_word_spans(text)
        originals = [s.extract(text) for s in spans]
        self.assertEqual([normalise_content_word(w) for w in originals],
                         ["strasse", "café", "color"])
        self.assertEqual([s.extract(text) for s in spans], ["Straße", "cafe\u0301", "COLOUR"])
        self.assertEqual(spans[2].start, 13)

    def test_dotted_initials_collapse_only_for_content(self):
        for dotted, plain in [("U.S.A.", "USA"), ("N.U.S", "NUS"), ("A.I.", "AI")]:
            with self.subTest(dotted=dotted):
                self.assertNotEqual(normalise_word(dotted), normalise_word(plain))
                self.assertEqual(normalise_content_word(dotted), normalise_content_word(plain))

    def test_other_dots_are_preserved(self):
        for word in ("Dr.", "3.14", "example.com"):
            self.assertEqual(normalise_content_word(word), word.casefold())

    def test_math_case_and_superscripts_survive_both_views(self):
        terms = ["O(n)", "o(n)", "O(N)", "O(n²)", "O(n2)", "o(N log N)", "O(n−1)"]
        text = ", ".join(terms) + "."
        spans = extract_word_spans(text)
        for view in (normalise_word, normalise_content_word):
            self.assertEqual([view(s.extract(text)) for s in spans], terms)

    def test_technical_symbols_stay_distinct(self):
        self.assertEqual([normalise_content_word(w) for w in ["C", "C++", "C#", "CS4225"]],
                         ["c", "c++", "c#", "cs4225"])

    def test_no_guessing_about_meaning_or_spelling(self):
        self.assertEqual(normalise_content_word("US"), normalise_content_word("us"))
        for word in ("four", "our", "definately", "studies", "don't", "well-known"):
            self.assertEqual(normalise_content_word(word), word)


class TestSpellingComparisons(TestCase):
    def test_wording_and_content_differ_for_spelling_pairs(self):
        for uk, us in (("colour", "color"), ("analyse", "analyze"),
                       ("centre", "center"), ("travelling", "traveling"),
                       ("defence", "defense"), ("normalisation", "normalization")):
            self.assertEqual(normalise_word(uk.upper()), uk)
            self.assertEqual(normalise_content_word(uk.upper()), us)
            self.assertEqual(normalise_content_word(us), us)

    def test_dictionary_is_unambiguous_in_both_directions(self):
        pairs = BRITISH_TO_AMERICAN
        self.assertTrue(set(pairs).isdisjoint(pairs.values()))
        self.assertEqual(len(pairs), len(set(pairs.values())))

    def test_count_occurrences_distinct_forms_and_mixed_pairs_separately(self):
        result = spelling_summary("Colour, colour! COLOR and behaviour.")
        self.assertEqual((result.british_count, result.american_count), (3, 1))
        self.assertEqual(result.distinct_variants, 3)
        self.assertEqual(result.british["colour"], 2)
        self.assertEqual(result.mixed_pairs, (("colour", "color"),))

    def test_comparison_keeps_passages_separate_and_ordered(self):
        first, second, third = compare_spellings(
            ["Analyse the colour.", "Analyze the color.", "Same word."]
        )
        self.assertEqual((first.british_count, first.american_count), (2, 0))
        self.assertEqual((second.british_count, second.american_count), (0, 2))
        self.assertEqual(third.distinct_variants, 0)
        self.assertEqual(first.mixed_pairs, ())

    def test_urls_and_addresses_do_not_supply_spelling_hits(self):
        result = spelling_summary("Email colour@example.com or visit https://site.sg/color.")
        self.assertEqual(result.distinct_variants, 0)

    def test_one_string_is_not_a_sequence_of_passages(self):
        with self.assertRaises(TypeError):
            compare_spellings("Colour")