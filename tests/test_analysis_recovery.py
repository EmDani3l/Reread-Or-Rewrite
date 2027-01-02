"""Failure isolation, recovery, sanitisation and interruption handling."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

from analysis.analysis_failures import TemporaryAnalysisError
from analysis.failure_context import failed_location, operation
from analysis.pipeline import compare, safe_compare

if __package__:
    from .test_analysis_pipeline import annotated
else:
    from test_analysis_pipeline import annotated


class TestAnalysisRecovery(TestCase):
    def setUp(self):
        self.texts = ["Green tea helps.", "Black coffee helps."]
        worker = patch("analysis.run._prepare", side_effect=annotated)
        self.worker = worker.start()
        self.addCleanup(worker.stop)

    def test_success_failure_success(self):
        expected = safe_compare(self.texts, check=True)
        with patch("analysis.pipeline.calculate_similarity", side_effect=RuntimeError()):
            failure = safe_compare(self.texts)
        self.assertTrue(failure.has_failure)
        recovered = safe_compare(self.texts, check=True)
        self.assertTrue(recovered.is_successful)
        self.assertEqual(recovered, expected)
        self.assertIsNot(recovered.result, expected.result)
        self.assertEqual(self.worker.call_count, 6)

    def test_no_automatic_retry(self):
        self.worker.side_effect = [TimeoutError(), *map(annotated, self.texts)]
        first = safe_compare(self.texts)
        assert first.failure is not None
        self.assertTrue(first.failure.retryable)
        self.assertEqual(self.worker.call_count, 1)
        self.assertTrue(safe_compare(self.texts).is_successful)
        self.assertEqual(self.worker.call_count, 3)

    def test_input_survives_midway_failure(self):
        texts = [*self.texts, self.texts[0]]
        snapshot = tuple(texts)
        self.worker.side_effect = [annotated(texts[0]), ValueError()]
        failed = safe_compare(texts)
        self.assertIsNone(failed.result)
        self.assertEqual(tuple(texts), snapshot)
        self.worker.side_effect = annotated
        recovered = safe_compare(texts)
        assert recovered.result is not None
        self.assertEqual(recovered.result.unique_passage_count, 2)
        self.assertEqual(self.worker.call_count, 4)

    def test_validation_after_failure(self):
        self.worker.side_effect = RuntimeError()
        self.assertTrue(safe_compare(self.texts).has_failure)
        outcome = safe_compare(["", "hello"])
        self.assertTrue(outcome.has_validation_errors)
        self.assertFalse(outcome.has_failure)
        self.assertEqual(self.worker.call_count, 1)

    def test_independent_failures(self):
        with patch("analysis.run.validate_run", side_effect=TimeoutError()):
            first = safe_compare(self.texts)
        with patch("analysis.pipeline.calculate_similarity", side_effect=RuntimeError()):
            second = safe_compare(self.texts)
        assert first.failure is not None and second.failure is not None
        self.assertEqual(first.failure.stage, "validation")
        self.assertEqual(second.failure.code, "similarity_failed")
        self.assertIsNone(failed_location())

    def test_nested_call(self):
        def outer(_text):
            nested = safe_compare(["", "green"])
            self.assertTrue(nested.has_validation_errors)
            with patch("analysis.run.validate_run", side_effect=RuntimeError()):
                inner = safe_compare(self.texts)
            assert inner.failure is not None
            self.assertEqual(inner.failure.stage, "validation")
            raise RuntimeError("outer")

        self.worker.side_effect = outer
        outcome = safe_compare(self.texts)
        assert outcome.failure is not None
        self.assertEqual(outcome.failure.stage, "preprocessing")

    def test_simultaneous_calls(self):
        barrier = Barrier(2, timeout=10)

        def process(text):
            if text == "bad":
                with operation("preprocessing", model=True):
                    barrier.wait()
                    raise OSError()
            if text == "slow":
                barrier.wait()
                raise TimeoutError()
            return annotated(text)

        self.worker.side_effect = process
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(safe_compare, [["bad", "tea"], ["green", "slow"]])
        assert a.failure is not None and b.failure is not None
        self.assertEqual((a.failure.code, a.failure.passage_number), ("model_unavailable", None))
        self.assertEqual((b.failure.code, b.failure.passage_number), ("temporary_failure", 2))
        self.assertTrue(safe_compare(self.texts).is_successful)

    def test_sanitised_output_and_no_automatic_logging(self):
        secret = "My private diary"
        error = ValueError(secret + " at C:/private/diary.txt")
        self.worker.side_effect = error
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output), self.assertNoLogs():
            outcome = safe_compare([secret, "Other passage"])
        self.assertEqual(output.getvalue(), "")
        failure = outcome.failure
        assert failure is not None
        exposed = repr((outcome, asdict(outcome), failure.message, failure.diagnostics()))
        for fragment in (secret, "C:/private", "diary.txt", "Other passage", "Traceback"):
            self.assertNotIn(fragment, exposed)
        self.assertEqual(failure.exception_type, "ValueError")

    def test_message_is_never_formatted(self):
        class Unprintable(RuntimeError):
            def __str__(self):
                raise AssertionError("Exception formatting attempted")

        with patch("analysis.pipeline.calculate_similarity", side_effect=Unprintable()):
            outcome = safe_compare(self.texts)
        assert outcome.failure is not None
        self.assertEqual(outcome.failure.code, "similarity_failed")

    def test_internal_defect_has_safe_fallback(self):
        self.worker.side_effect = AssertionError("private assertion")
        outcome = safe_compare(self.texts)
        assert outcome.failure is not None
        self.assertEqual(outcome.failure.code, "unexpected_failure")
        self.assertFalse(outcome.failure.retryable)
        self.assertNotIn("private", outcome.failure.message)

    def test_misleading_temporary_message(self):
        self.worker.side_effect = RuntimeError("temporary_failure")
        outcome = safe_compare(self.texts)
        assert outcome.failure is not None
        self.assertFalse(outcome.failure.retryable)

    def test_explicit_transient_inside_statistics(self):
        with patch("analysis.descriptive.calculate_passage_statistics",
                   side_effect=TemporaryAnalysisError("private")) as worker:
            outcome = safe_compare(self.texts)
        worker.assert_called_once()
        assert outcome.failure is not None
        self.assertTrue(outcome.failure.retryable)
        self.assertEqual(outcome.failure.stage, "statistics")
        self.assertEqual(outcome.failure.passage_number, 1)

    def test_interruption_propagates(self):
        for exception in (KeyboardInterrupt, SystemExit, GeneratorExit):
            with self.subTest(exception=exception), self.assertRaises(exception):
                self.worker.side_effect = exception()
                safe_compare(self.texts)
            self.assertIsNone(failed_location())

    def test_resource_failures_propagate_through_wrappers(self):
        for exception in (MemoryError, RecursionError):
            with self.subTest(exception=exception), self.assertRaises(exception):
                self.worker.side_effect = exception()
                safe_compare(self.texts)

    def test_strict_after_safe(self):
        with patch("analysis.run.validate_run", side_effect=RuntimeError("internal")):
            self.assertTrue(safe_compare(self.texts).has_failure)
            with self.assertRaisesRegex(RuntimeError, "internal"):
                compare(self.texts)
        self.assertTrue(safe_compare(self.texts).is_successful)

    def test_checked_failure_then_unchecked_success(self):
        with patch("analysis.run.check_consistency", side_effect=ValueError()):
            outcome = safe_compare(self.texts, check=True)
            self.assertTrue(outcome.has_failure)
            self.assertTrue(safe_compare(self.texts).is_successful)
        self.assertTrue(safe_compare(self.texts, check=True).is_successful)
