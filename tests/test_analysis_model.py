"""Exercise the real model lookup boundary in the English preprocessing pipeline."""

from unittest import TestCase
from unittest.mock import patch

from analysis.pipeline import compare, safe_compare
from analysis.run import PreprocessingError


class TestAnalysisModel(TestCase):
    texts = ("Cats chase mice.", "Cats chase birds.")

    def test_missing_model(self):
        with patch("analysis.preprocessing.get_nlp", side_effect=OSError("private path")) as load:
            outcome = safe_compare(self.texts, check=True)
        load.assert_called_once_with()
        assert outcome.failure is not None
        self.assertEqual(outcome.failure.code, "model_unavailable")
        self.assertIsNone(outcome.failure.passage_number)
        self.assertFalse(outcome.failure.retryable)
        self.assertNotIn("private", repr(outcome))

    def test_model_timeout(self):
        with patch("analysis.preprocessing.get_nlp", side_effect=TimeoutError()) as load:
            outcome = safe_compare(self.texts)
        load.assert_called_once_with()
        assert outcome.failure is not None
        self.assertEqual(outcome.failure.code, "temporary_failure")
        self.assertTrue(outcome.failure.retryable)
        self.assertIsNone(outcome.failure.passage_number)

    def test_strict_model_cause(self):
        cause = OSError("model load")
        with (patch("analysis.preprocessing.get_nlp", side_effect=cause),
              self.assertRaises(PreprocessingError) as raised):
            compare(self.texts)
        self.assertIs(raised.exception.__cause__, cause)

    def test_real_recovery(self):
        with patch("analysis.preprocessing.get_nlp", side_effect=OSError()):
            self.assertTrue(safe_compare(self.texts).has_failure)
        result = safe_compare(self.texts, check=True).result
        assert result is not None
        self.assertEqual(result.similarity.pair(0, 1).wording.jaccard.value, 0.5)

    def test_number_only_is_success(self):
        outcome = safe_compare(["43", "forty-three"], check=True)
        self.assertFalse(outcome.has_errors)
        self.assertTrue(outcome.has_warnings)
        assert outcome.result is not None
        self.assertIsNone(outcome.result.similarity.pair(0, 1).wording.jaccard.value)
