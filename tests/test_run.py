"""Run coordination with explicit stand-ins for the expensive passage processor."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import call, patch

from analysis.passage import ProcessedPassage, TextSpan, WrittenWord
from analysis.run import PreprocessingError, prepare_run
from analysis.validation import ValidationLimits
from analysis.version import PREPROCESSING_VERSION


def prepared(text: str) -> ProcessedPassage:
    span = TextSpan(0, len(text))
    word = WrittenWord(span, text, (text,))
    return ProcessedPassage(
        text, (word,), sentences=(span,), paragraphs=(span,),
        spacy_version="test", model_version="english-test",
        linguistic_version="terms-test", punctuation_version="punctuation-test",
    )


class TestPrepareRun(TestCase):
    def setUp(self):
        worker = patch("analysis.run._prepare", side_effect=prepared)
        self.process = worker.start()
        self.addCleanup(worker.stop)

    def test_invalid_submissions_never_processed(self):
        for value in (None, "ab", [], ["a"], ["a"] * 7, ["a", 5], ["a", ""]):
            result = prepare_run(value)
            self.assertFalse(result.is_valid)
            self.assertTrue(result.has_errors)
            self.assertEqual(result.passages, ())
            self.assertIsNone(result.versions)
        self.process.assert_not_called()

    def test_all_errors_before_work(self):
        result = prepare_run(["Valid", " ", "!!!", None])
        self.assertEqual([e.passage_number for e in result.errors], [2, 3, 4])
        self.process.assert_not_called()

    def test_invalid_run_retains_duplicate_warnings(self):
        result = prepare_run(["a", "a", ""])
        self.assertEqual([w.code for w in result.warnings], ["duplicate"])
        self.assertEqual(result.passage_count, 0)
        self.assertEqual(result.total_character_count, 0)
        self.process.assert_not_called()

    def test_custom_limits(self):
        limits = ValidationLimits(max_total_characters=5, short_word_count=1)
        self.assertFalse(prepare_run(["abc", "def"], limits).is_valid)
        self.process.assert_not_called()
        result = prepare_run(["abc", "de"], limits)
        self.assertTrue(result.is_valid)
        self.assertFalse(result.has_warnings)

    def test_order(self):
        texts = ("Gamma", "Alpha", "Beta")
        result = prepare_run(texts)
        self.assertEqual(tuple(p.original_text for p in result.passages), texts)
        self.assertTrue(result.is_valid)
        self.assertFalse(result.has_errors)

    def test_reuse_within_run(self):
        result = prepare_run(["Hi", "Bye", "Hi", "Hi"])
        self.assertEqual(self.process.call_args_list, [call("Hi"), call("Bye")])
        self.assertIs(result.passages[0], result.passages[2])
        self.assertEqual(result.passage_count, 4)
        self.assertEqual(result.total_word_count, 4)
        self.assertEqual(result.total_character_count, 9)

    def test_duplicate_positions_keep_warnings(self):
        result = prepare_run(["Hi", "Bye", "Hi"])
        self.assertTrue(result.has_warnings)
        self.assertEqual([w.passage_number for w in result.warnings if w.code == "short"],
                         [1, 2, 3])
        self.assertEqual([w.passage_number for w in result.warnings if w.code == "duplicate"],
                         [3])

    def test_whitespace_and_case_are_distinct(self):
        texts = ["Hi", "hi", "Hi ", "Hi!", " Hi"]
        prepare_run(texts)
        self.assertEqual(self.process.call_count, 5)

    def test_no_cross_run_cache(self):
        for _ in range(2):
            prepare_run(["Hi", "Hi"])
        self.assertEqual(self.process.call_count, 2)

    def test_versions(self):
        result = prepare_run(["a", "b"])
        self.assertEqual(PREPROCESSING_VERSION, "1.0.0")
        self.assertEqual(result.preprocessing_version, PREPROCESSING_VERSION)
        if result.versions is None:
            self.fail("Missing component versions")
        self.assertEqual(result.versions.model, "english-test")
        self.assertEqual(result.versions.punctuation, "punctuation-test")

    def test_reject_version_mismatch(self):
        self.process.side_effect = [prepared("a"), replace(prepared("b"), model_version="other")]
        with self.assertRaises(PreprocessingError) as error:
            prepare_run(["a", "b"])
        self.assertEqual(error.exception.passage_number, 2)

    def test_missing_version(self):
        self.process.side_effect = [replace(prepared("a"), spacy_version="")]
        with self.assertRaises(PreprocessingError):
            prepare_run(["a", "b"])

    def test_source_mismatch(self):
        self.process.side_effect = [prepared("different")]
        with self.assertRaises(PreprocessingError):
            prepare_run(["a", "b"])

    def test_failure_stops_run_without_exposing_input(self):
        cause = RuntimeError("internal details from secret text")
        self.process.side_effect = [prepared("a"), cause]
        with self.assertRaises(PreprocessingError) as error:
            prepare_run(["a", "secret text", "c"])
        self.assertEqual(self.process.call_count, 2)
        self.assertEqual(error.exception.passage_number, 2)
        self.assertIs(error.exception.__cause__, cause)
        self.assertNotIn("secret", str(error.exception))

    def test_optional_checks_only_once_per_distinct_text(self):
        with patch("analysis.run.check_consistency") as check:
            prepare_run(["a", "b"])
            check.assert_not_called()
            prepare_run(["a", "a", "b"], check=True)
            self.assertEqual(check.call_count, 2)

    def test_failed_check_stops_run(self):
        with self.assertRaises(PreprocessingError) as error:
            prepare_run(["a", "b"], check=True)
        self.assertIsInstance(error.exception.__cause__, ValueError)
