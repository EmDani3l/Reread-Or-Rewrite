"""Integration tests with the project's installed Phase 3.7 pipeline."""

from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.measures import relative_frequency
from analysis.preprocessing import prepare_passage
from analysis.punctuation import punctuation_counts
from analysis.run import prepare_run


class TestDescriptivePipeline(TestCase):
    def test_comma_example(self):
        def sample(count: int, commas: int) -> str:
            words = ["cats," if i < commas else "cats" for i in range(count)]
            return " ".join(words) + "."

        run = prepare_run([sample(50, 4), sample(100, 8)])
        result = calculate_run_statistics(run)
        for i, (words, commas) in enumerate(((50, 4), (100, 8))):
            total = result.passages[i].lengths.word_count
            actual = punctuation_counts(run.passages[i])["comma"]
            self.assertEqual((total, actual), (words, commas))
            self.assertEqual(relative_frequency(actual, total, 10), 0.8)
            self.assertEqual(relative_frequency(actual, total, 25), 2)

    def test_distinct_lengths_for_number_forms(self):
        run = prepare_run(["We read 43 reports.", "We read forty three reports."])
        result = calculate_run_statistics(run)
        self.assertEqual([s.lengths.word_count for s in result.passages], [4, 5])

    def test_reference_adjustment(self):
        p = prepare_passage("Go https://example.org and help@example.org.")
        s = calculate_passage_statistics(p)
        self.assertEqual(s.lengths.reference_word_indices, (1, 3))
        self.assertEqual(s.lengths.average_word_length_excluding_references, 2.5)

    def test_word_and_token_difference(self):
        p = prepare_passage("I don't know.")
        self.assertGreater(len(p.tokens), p.word_count)
        self.assertEqual(calculate_passage_statistics(p).sentences.words_per_sentence.values, (3,))

    def test_no_second_model_call(self):
        run = prepare_run(["Cats sleep.", "Dogs bark."])
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            result = calculate_run_statistics(run)
        self.assertEqual(result.passage_count, 2)

    def test_paragraphs(self):
        text = "Cats sleep.\r\n\r\nDogs bark."
        p = prepare_passage(text)
        s = calculate_passage_statistics(p)
        self.assertEqual(s.paragraphs.words_per_paragraph.values, (2, 2))
        self.assertEqual(s.lengths.character_count, len(text))
        self.assertEqual(s.paragraphs.single_sentence_percentage, 100)

    def test_all_six_positions(self):
        run = prepare_run(["Go.", "Go.", "Wait here.", "Go.", "Wait here.", "Now."])
        results = calculate_run_statistics(run)
        self.assertEqual(results.passage_count, 6)
        self.assertEqual([s.lengths.word_count for s in results.passages], [1, 1, 2, 1, 2, 1])
        self.assertIs(results.passages[0], results.passages[3])

    def test_unavailable_on_empty_direct_passage(self):
        result = calculate_passage_statistics(prepare_passage(""))
        self.assertEqual(result.lengths.word_count, 0)
        self.assertIsNone(result.sentences.average_sentence_length)
        self.assertIsNone(result.paragraphs.single_sentence_percentage)
