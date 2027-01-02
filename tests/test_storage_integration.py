"""Real English model, numerical preprocessing, grammar and browser-facing queries."""

from unittest import TestCase
from unittest.mock import patch

from analysis.analysis_config import AnalysisConfig
from analysis.ngrams import DiscoveryConfig
from analysis.pipeline import safe_compare
from analysis.serialisation import dumps_result, loads_result


class TestStorageIntegration(TestCase):
    def restore(self, *texts, config=AnalysisConfig()):
        outcome = safe_compare(texts, config=config, check=True)
        if outcome.result is None:
            self.fail(str(outcome.failure or outcome.errors))
        live = outcome.result
        payload = dumps_result(live)
        with (patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("model used")),
              patch("analysis.run._prepare", side_effect=AssertionError("preprocessing used"))):
            saved = loads_result(payload, texts)
            self.assertEqual(saved.statistics.passages, live.statistics.passages)
            self.assertEqual(saved.statistics.discovery, live.statistics.discovery)
            self.assertEqual(saved.similarity, live.similarity)
            self.assertEqual(saved.warnings, outcome.warnings)
            self.assertEqual(dumps_result(saved), payload)
        return saved

    def test_contractions(self):
        text = "We don’t agree. We don't agree."
        s = self.restore(text, "We do not agree.")
        row = s.similarity.pair(0, 1).phrases.at(2).phrase(("we", "don't"))
        self.assertEqual([span.extract(text) for span in row.first.spans], ["We don’t", "We don't"])

    def test_linguistic_evidence(self):
        s = self.restore("The dogs chased the cats.", "The dog chased the cat.")
        row = s.similarity.pair(0, 1).phrases.at(2, "normalised").phrase(("the", "dog"))
        self.assertEqual(row.values(), (1, 1))

    def test_numerical_and_reference_only(self):
        s = self.restore("43", "forty-three", "2 million", "10:30 AM", "https://example.org", "Read books.")
        for i in range(5):
            self.assertEqual(s.similarity.pair(i, 5).wording.cosine.reason, "no_vocabulary_first")

    def test_special_formats(self):
        self.restore("From 2 to 5 million people visited on 2024-03-12.",
                     "At 10:30 AM we reviewed 3/4 of the reports.")

    def test_paragraphs(self):
        text = "  Café 🙂\r\n\r\n“We’re ready!”  "
        result = self.restore(text, "Café")
        self.assertEqual(len(result.passages[0].paragraphs), 2)

    def test_lists(self):
        result = self.restore("1. Green tea\n2. Red apples", "Green tea red apples.")
        self.assertEqual(result.similarity.pair(0, 1).phrases.at(2).phrase(("tea", "red")).values(), (0, 1))

    def test_predefined_and_patterns(self):
        self.restore("In addition, it works. In addition, it helps.",
                     "It’s not about the quantity of data, it is about the quality of analysis.")

    def test_wide_range(self):
        text = "The creative team analysed different colours and compared several carefully selected designs today."
        result = self.restore(text, "Green tea helps.", text,
                              config=AnalysisConfig(discovery=DiscoveryConfig(2, 10), window_size=2))
        self.assertEqual(result.similarity.phrase_matrix(10, metric="cosine").cell(0, 2).value, 1)
