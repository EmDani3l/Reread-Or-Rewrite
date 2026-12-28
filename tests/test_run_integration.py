"""Run these with the existing spaCy English model and numerical modules."""

from unittest import TestCase
from unittest.mock import patch

from analysis.preprocessing import prepare_passage
from analysis.run import PreprocessingError, prepare_run


class TestRunIntegration(TestCase):
    def test_realistic_run(self):
        texts = (
            "Dr. Tan analysed 43 reports — approximately 25% of the total. He didn't find issues.",
            "Dr. Tan analyzed forty-three reports, approximately 25% of the total. He did not find issues.",
            "1. Review forty-three reports.\n2. Identify issues.\n3. Submit findings by 10:30 a.m.",
        )
        result = prepare_run(texts, check=True)
        self.assertTrue(result.is_valid)
        self.assertEqual(tuple(p.original_text for p in result.passages), texts)
        a, b, c = result.passages
        self.assertIn("not", a.content_terms)
        self.assertIn("not", b.content_terms)
        self.assertTrue(any(m.category == "em_dash" for m in a.punctuation))
        self.assertEqual(len(c.list_markers), 3)

    def test_exact_duplicate_call_count(self):
        with patch("analysis.preprocessing.prepare_passage", wraps=prepare_passage) as worker:
            result = prepare_run(["Hi.", "Hi.", "Bye."], check=True)
            self.assertEqual(worker.call_count, 2)
            self.assertIs(result.passages[0], result.passages[1])
            self.assertEqual(result.total_word_count, 3)

    def test_invalid_input_skips_pipeline(self):
        with patch("analysis.preprocessing.get_nlp") as nlp:
            result = prepare_run(["Valid.", "  "], check=True)
            self.assertTrue(result.has_errors)
            nlp.assert_not_called()

    def test_no_reanalysis_of_metadata(self):
        p = prepare_passage("He didn't agree.")
        result = prepare_run([p.original_text, "I agree."], check=True)
        self.assertEqual(result.passages[0], p)

    def test_numeric_warnings(self):
        texts = ["43", "forty-three", "10:30", "2024-03-12", "10–20", "2 million"]
        result = prepare_run(texts, check=True)
        numbers = [w.passage_number for w in result.warnings if w.code == "numbers_only"]
        self.assertEqual(numbers, [1, 2, 3, 4, 5, 6])
        self.assertFalse(any(w.code in {"no_vocabulary", "no_content"} for w in result.warnings))

    def test_only_addresses_and_stopwords(self):
        result = prepare_run(["help@example.com", "the and of"], check=True)
        codes = {(w.passage_number, w.code) for w in result.warnings}
        self.assertIn((1, "no_vocabulary"), codes)
        self.assertIn((2, "no_content"), codes)
        self.assertTrue(result.is_valid)

    def test_preserve_line_endings_and_unicode(self):
        text = "  Café 🙂\r\n\r\n“We’re ready!”  "
        result = prepare_run([text, "Café"], check=True)
        self.assertEqual(result.total_character_count, len(text) + 4)
        self.assertEqual(len(result.passages[0].paragraphs), 2)

    def test_model_failure(self):
        with patch("analysis.preprocessing.get_nlp", side_effect=OSError("missing pipeline")):
            with self.assertRaises(PreprocessingError) as error:
                prepare_run(["First text", "Second text"])
        self.assertEqual(error.exception.passage_number, 1)
        self.assertIsInstance(error.exception.__cause__, OSError)
