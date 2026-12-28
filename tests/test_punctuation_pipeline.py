"""Integration tests using the installed English model and numerical pipeline."""

from unittest import TestCase
from unittest.mock import patch

from analysis.preprocessing import prepare_passage
from analysis.punctuation import VERSION, classify_punctuation, punctuation_counts


class TestPunctuationPipeline(TestCase):
    def test_empty(self):
        p = prepare_passage("")
        self.assertEqual(p.punctuation, ())
        self.assertEqual(p.punctuation_version, VERSION)

    def test_decimal_and_comma(self):
        p = prepare_passage("We paid 1,250.50, then left.")
        self.assertEqual(punctuation_counts(p), {"comma": 1, "full_stop": 1})
        self.assertEqual(punctuation_counts(p, "raw"), {",": 2, ".": 2})

    def test_time_and_date(self):
        p = prepare_passage("We met at 10:30 on 2024-03-12.")
        self.assertEqual(punctuation_counts(p), {"full_stop": 1})
        self.assertEqual(punctuation_counts(p, "raw")[":"], 1)

    def test_range(self):
        p = prepare_passage("We need 10–20 reports.")
        self.assertIn("range_separator", [m.role for m in p.punctuation])
        self.assertEqual(punctuation_counts(p), {"full_stop": 1})

    def test_number_and_compound(self):
        p = prepare_passage("We reviewed forty-three well-known reports.")
        self.assertEqual([m.role for m in p.punctuation],
                         ["numeric_hyphen", "compound_hyphen", "sentence"])

    def test_quotes_and_contraction(self):
        p = prepare_passage("“I don't agree.”")
        self.assertEqual(len(p.punctuation_pairs), 1)
        self.assertTrue(p.punctuation_pairs[0].matched)
        self.assertEqual(punctuation_counts(p, "specialised")["contraction"], 1)

    def test_list_and_url(self):
        p = prepare_passage("1. Visit https://example.com.\n2) Save it!")
        self.assertEqual(punctuation_counts(p), {"full_stop": 1, "exclamation": 1})
        self.assertEqual(punctuation_counts(p, "specialised")["list_marker"], 2)

    def test_idempotent_without_model(self):
        p = prepare_passage("Dr. Lee read 43 reports. Really?!")
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            result = classify_punctuation(p)
        self.assertEqual(result, p)
        self.assertIs(result.numerical_analysis, p.numerical_analysis)
        self.assertIs(result.words, p.words)
        self.assertIs(result.alignments, p.alignments)
        self.assertIs(result.sentences, p.sentences)

    def test_technical_and_prose(self):
        p = prepare_passage("We use O(n) (linear time).")
        self.assertEqual(len(p.punctuation_pairs), 1)
        self.assertEqual(punctuation_counts(p)["parenthesis"], 2)

    def test_repeated_source_positions(self):
        text = "Yes! Yes! Yes!"
        p = prepare_passage(text)
        self.assertEqual([m.span.start for m in p.punctuation], [3, 8, 13])
        self.assertEqual([m.span.extract(text) for m in p.punctuation], ["!"] * 3)
