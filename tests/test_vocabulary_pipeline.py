"""Integrate with the installed English pipeline and numerical recognisers."""

from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.preprocessing import prepare_passage
from analysis.run import prepare_run


class TestVocabularyPipeline(TestCase):
    def test_existing_terms_are_authoritative(self):
        p = prepare_passage("Dr. Lee reviewed 43 reports. We reviewed them again!")
        views = calculate_passage_statistics(p).vocabulary
        for view, terms in ((views.wording, p.wording_terms), (views.content, p.content_terms)):
            self.assertEqual(view.total_terms, len(terms))
            self.assertEqual({e.term: e.frequency for e in view.entries}, Counter(terms))

    def test_highlights_use_original_spelling(self):
        p = prepare_passage("Dogs chase dogs. Dogs sleep.")
        v = calculate_passage_statistics(p).vocabulary.wording
        dogs = next(e for e in v.entries if e.term == "dogs")
        self.assertEqual(dogs.original_forms, (("Dogs", 2), ("dogs", 1)))
        self.assertEqual([p.words[i].span.extract(p.original_text) for i in dogs.word_indices],
                         ["Dogs", "dogs", "Dogs"])

    def test_contraction_expansion(self):
        p = prepare_passage("We don't agree.")
        views = calculate_passage_statistics(p).vocabulary
        self.assertIn("don't", [e.term for e in views.wording.entries])
        negation = next(e for e in views.content.entries if e.term == "not")
        self.assertEqual(negation.original_forms, (("don't", 1),))

    def test_numbers_and_references(self):
        p = prepare_passage("Read 43 reports at https://example.org.")
        v = calculate_passage_statistics(p).vocabulary.wording
        self.assertEqual(v.total_terms, 3)
        self.assertEqual(v.occurrence_word_indices, (0, 2, 3))
        self.assertEqual(v.entries[0].rate(10), 2)

    def test_only_numbers(self):
        views = calculate_passage_statistics(prepare_passage("43")).vocabulary
        for view in (views.wording, views.content):
            self.assertEqual(view.total_terms, 0)
            self.assertIsNone(view.ttr)
            self.assertIsNone(view.concentration(5).percentage)

    def test_across_paragraphs(self):
        p = prepare_passage("Cats sleep.\n\nDogs bark.")
        v = calculate_passage_statistics(p, window_size=3).vocabulary.wording
        self.assertEqual(v.mattr.window_count, 2)
        self.assertEqual(v.window_word_indices(0), (0, 1, 2))

    def test_default_window(self):
        p = prepare_passage(" ".join(["cats"] * 26))
        v = calculate_passage_statistics(p).vocabulary.wording
        self.assertEqual(v.mattr.values, (4, 4))
        self.assertEqual(v.mattr.mean, 4)

    def test_duplicate_run_without_reparsing(self):
        run = prepare_run(["Cats sleep.", "Dogs bark.", "Cats sleep."])
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            result = calculate_run_statistics(run)
        self.assertIs(result.passages[0].vocabulary, result.passages[2].vocabulary)
        self.assertEqual(result.passages[0].lengths.word_count, 2)
