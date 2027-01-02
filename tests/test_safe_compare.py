"""Inject stage failures while running the real statistics and similarity code."""

from dataclasses import replace
from typing import Any
from unittest import TestCase
from unittest.mock import patch

from analysis.analysis_config import AnalysisConfig
from analysis.analysis_failures import AnalysisFailure
from analysis.descriptive import StatisticsError
from analysis.ngrams import DiscoveryConfig
from analysis.pipeline import compare, safe_compare
from analysis.run import PreprocessingError
from analysis.validation import ValidationLimits

if __package__:
    from .test_analysis_pipeline import annotated
else:
    from test_analysis_pipeline import annotated


class TestSafeCompare(TestCase):
    def setUp(self):
        self.texts = ["Green tea helps.", "Black coffee helps.", "We drink tea."]
        worker = patch("analysis.run._prepare", side_effect=annotated)
        self.prepare = worker.start()
        self.addCleanup(worker.stop)

    def failure(self, target, stage, number=None, *, error=None, check=False):
        with patch(target, side_effect=error or RuntimeError("private")) as broken:
            outcome = safe_compare(self.texts, check=check)
        self.assertEqual(broken.call_count, 1)
        self.assertIsNone(outcome.result)
        self.assertEqual((outcome.errors, outcome.warnings), ((), ()))
        self.assertTrue(outcome.has_failure)
        failure = outcome.failure
        assert failure is not None
        self.assertEqual((failure.stage, failure.code, failure.passage_number),
                         (stage, stage + "_failed", number))
        self.assertFalse(failure.retryable)

    def test_success_equal_to_strict(self):
        for check in (False, True):
            self.assertEqual(compare(self.texts, check=check), safe_compare(self.texts, check=check))

    def test_custom_options(self):
        config = AnalysisConfig(limits=ValidationLimits(short_word_count=3), window_size=2,
                                discovery=DiscoveryConfig(2, 8))
        outcome = safe_compare(self.texts, config=config, check=True)
        self.assertEqual(outcome, compare(self.texts, config=config, check=True))
        self.assertFalse(outcome.has_warnings)

    def test_no_result_and_failure_together(self):
        outcome = safe_compare(self.texts)
        self.assertTrue(outcome.is_successful)
        with self.assertRaises(ValueError):
            replace(outcome, failure=AnalysisFailure("similarity_failed", "similarity"))

    def test_invalid_inputs_are_validation_outcomes(self):
        for values in ([None, 9], ["a", "a", ""], None, "only", (), ["a"] * 7):
            outcome = safe_compare(values)
            self.assertEqual(outcome, compare(values))
            self.assertTrue(outcome.has_validation_errors)
            self.assertIsNone(outcome.failure)
        self.prepare.assert_not_called()

    def test_api_misuse_raises(self):
        bad: Any = 1
        with self.assertRaises(TypeError):
            safe_compare(self.texts, config=bad)
        with self.assertRaises(TypeError):
            safe_compare(self.texts, check=bad)
        self.prepare.assert_not_called()

    def test_unavailable_scores_are_success(self):
        outcome = safe_compare(["the and", "the and"], check=True)
        result = outcome.result
        assert result is not None
        self.assertTrue(outcome.has_warnings)
        self.assertFalse(outcome.has_errors)
        self.assertIsNone(result.similarity.pair(0, 1).content.cosine.value)

    def test_validation_exception(self):
        self.failure("analysis.run.validate_run", "validation")
        self.prepare.assert_not_called()

    def test_snapshot_exception(self):
        class BrokenList(list):
            def __iter__(self):
                raise RuntimeError("private")
        failure = safe_compare(BrokenList(self.texts)).failure
        assert failure is not None
        self.assertEqual(failure.code, "validation_failed")
        self.prepare.assert_not_called()

    def test_preprocessing_positions(self):
        for position in (1, 2, 3):
            with self.subTest(position=position), patch("analysis.pipeline.calculate_run_statistics") as stats:
                self.prepare.reset_mock()
                self.prepare.side_effect = [annotated(t) for t in self.texts[:position-1]] + [ValueError()]
                failure = safe_compare(self.texts).failure
                assert failure is not None
                self.assertEqual((failure.code, failure.passage_number), ("preprocessing_failed", position))
                self.assertEqual(self.prepare.call_count, position)
                stats.assert_not_called()

    def test_failure_after_duplicate_preserves_position(self):
        self.prepare.side_effect = [annotated(self.texts[0]), RuntimeError()]
        failure = safe_compare([self.texts[0], *self.texts]).failure
        assert failure is not None
        self.assertEqual(failure.passage_number, 3)
        self.assertEqual(self.prepare.call_count, 2)

    def test_ordinary_os_error_is_not_a_missing_model(self):
        self.failure("analysis.run._prepare", "preprocessing", 1, error=OSError("missing model"))

    def test_failure_collecting_warnings(self):
        self.failure("analysis.run.completed_passage_warnings", "preprocessing", 1)

    def test_passage_statistics(self):
        with patch("analysis.pipeline.calculate_similarity") as score:
            self.failure("analysis.descriptive.calculate_passage_statistics", "statistics", 1)
            score.assert_not_called()

    def test_statistics_after_duplicates(self):
        from analysis.descriptive import calculate_passage_statistics
        first = self.texts[0]
        with patch("analysis.descriptive.calculate_passage_statistics",
                   side_effect=[calculate_passage_statistics(annotated(first)), LookupError()]):
            failure = safe_compare([first, first, self.texts[1]]).failure
        assert failure is not None
        self.assertEqual((failure.stage, failure.passage_number), ("statistics", 3))

    def test_run_statistics(self):
        self.failure("analysis.descriptive.compare_discoveries", "statistics")

    def test_vocabulary_comparison(self):
        with patch("analysis.pipeline.AnalysisMetadata") as metadata:
            self.failure("analysis.similarity.compare_vocabulary", "similarity")
            metadata.assert_not_called()

    def test_phrase_comparison(self):
        self.failure("analysis.similarity.PhraseScorer.pair", "similarity")

    def test_failure_in_later_pair_discards_earlier_scores(self):
        from analysis.similarity import compare_vocabulary
        calls = 0

        def fail_after_first_pair(*args):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("private")
            return compare_vocabulary(*args)

        with patch("analysis.similarity.compare_vocabulary", side_effect=fail_after_first_pair):
            outcome = safe_compare(self.texts)
        self.assertEqual(calls, 3)
        self.assertIsNone(outcome.result)
        self.assertTrue(outcome.has_failure)

    def test_metadata(self):
        self.failure("analysis.pipeline.AnalysisMetadata", "assembly", error=ValueError())

    def test_result_assembly(self):
        with patch("analysis.pipeline.check_pipeline") as verify:
            self.failure("analysis.pipeline.AnalysisResult", "assembly", check=True)
            verify.assert_not_called()

    def test_preprocessing_check(self):
        self.failure("analysis.run.check_consistency", "consistency", 1, check=True)

    def test_statistics_passage_check(self):
        self.failure("analysis.statistics_consistency.check_passage_statistics",
                     "consistency", 1, check=True, error=ValueError())

    def test_statistics_run_check(self):
        self.failure("analysis.descriptive.check_run_statistics", "consistency", check=True)

    def test_similarity_check(self):
        self.failure("analysis.similarity_consistency.check_similarity", "consistency", check=True)

    def test_final_check(self):
        self.failure("analysis.pipeline.check_pipeline", "consistency", check=True)

    def test_disabled_checks(self):
        with patch("analysis.pipeline.check_pipeline", side_effect=RuntimeError()) as verify:
            self.assertTrue(safe_compare(self.texts).is_successful)
            verify.assert_not_called()

    def test_strict_preprocessing_cause(self):
        cause = OSError("internal")
        self.prepare.side_effect = cause
        with self.assertRaises(PreprocessingError) as raised:
            compare(self.texts)
        self.assertIs(raised.exception.__cause__, cause)

    def test_strict_statistics_cause(self):
        cause = RuntimeError("internal")
        with (patch("analysis.descriptive.calculate_passage_statistics", side_effect=cause),
              self.assertRaises(StatisticsError) as raised):
            compare(self.texts)
        self.assertIs(raised.exception.__cause__, cause)

    def test_strict_original_exception(self):
        for target in ("analysis.run.validate_run", "analysis.pipeline.calculate_similarity",
                       "analysis.pipeline.check_pipeline"):
            cause = RuntimeError("internal")
            with patch(target, side_effect=cause), self.assertRaises(RuntimeError) as raised:
                compare(self.texts, check=True)
            self.assertIs(raised.exception, cause)
