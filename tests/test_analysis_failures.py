"""Public outcome invariants, failure classification and diagnostic privacy."""

from dataclasses import FrozenInstanceError, asdict, replace
from typing import Any
from unittest import TestCase

from analysis.analysis_failures import AnalysisFailure, TemporaryAnalysisError, describe_failure
from analysis.analysis_results import AnalysisOutcome
from analysis.analysis_version import ANALYSIS_VERSION
from analysis.failure_context import Location
from analysis.validation import Issue


class TestAnalysisFailures(TestCase):
    def setUp(self):
        self.failure = AnalysisFailure("statistics_failed", "statistics", 2)
        self.issue = Issue("empty", "Empty.", 1)

    def test_public_message(self):
        self.assertEqual(self.failure.message, "Statistics could not be calculated for Text 2.")
        self.assertFalse(self.failure.retryable)
        self.assertEqual(AnalysisFailure("preprocessing_failed", "preprocessing", 3).message,
                         "Text 3 could not be processed.")

    def test_run_wide_failure(self):
        failure = AnalysisFailure("similarity_failed", "similarity")
        self.assertIsNone(failure.passage_number)
        self.assertTrue(failure.message)

    def test_immutable(self):
        for key in ("stage", "code", "passage_number", "exception_type"):
            with self.assertRaises(FrozenInstanceError):
                setattr(self.failure, key, "changed")

    def test_invalid_identifiers(self):
        bad: tuple[Any, ...] = ("unknown", None, 1, [], False)
        for value in bad:
            for key in ("stage", "code", "exception_type"):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    replace(self.failure, **{key: value})

    def test_code_stage_mismatch(self):
        with self.assertRaises(ValueError):
            AnalysisFailure("validation_failed", "statistics")
        with self.assertRaises(ValueError):
            AnalysisFailure("model_unavailable", "assembly")
        with self.assertRaises(ValueError):
            AnalysisFailure("temporary_failure", "consistency")

    def test_invalid_positions(self):
        values: tuple[Any, ...] = (0, -1, 7, 1.0, True, "1")
        for number in values:
            with self.subTest(number=number), self.assertRaises(ValueError):
                replace(self.failure, passage_number=number)

    def test_run_wide_codes_reject_passage_number(self):
        with self.assertRaises(ValueError):
            AnalysisFailure("model_unavailable", "preprocessing", 1)
        with self.assertRaises(ValueError):
            AnalysisFailure("assembly_failed", "assembly", 1)

    def test_failure_outcome(self):
        outcome = AnalysisOutcome(None, failure=self.failure)
        self.assertTrue(outcome.has_failure)
        self.assertTrue(outcome.has_errors)
        self.assertFalse(outcome.has_validation_errors)
        self.assertFalse(outcome.has_warnings)
        self.assertFalse(outcome.is_successful)
        self.assertEqual(outcome.errors, ())

    def test_old_positional_construction(self):
        outcome = AnalysisOutcome(None, (self.issue,), ())
        self.assertTrue(outcome.has_validation_errors)
        self.assertTrue(outcome.has_errors)
        self.assertFalse(outcome.has_failure)
        self.assertIsNone(outcome.failure)

    def test_issue_and_failure_exclusive(self):
        with self.assertRaises(ValueError):
            AnalysisOutcome(None, errors=(self.issue,), failure=self.failure)
        with self.assertRaises(ValueError):
            AnalysisOutcome(None, warnings=(self.issue,), failure=self.failure)

    def test_invalid_failure_type(self):
        wrong: Any = RuntimeError("private")
        with self.assertRaises(TypeError):
            AnalysisOutcome(None, failure=wrong)

    def test_diagnostic_fields(self):
        failure = describe_failure(ValueError("private"), None, "statistics", 2)
        expected = {"code": "statistics_failed", "stage": "statistics", "passage_number": 2,
                    "exception_type": "ValueError", "analysis_version": ANALYSIS_VERSION}
        self.assertEqual(failure.diagnostics(), expected)
        failure.diagnostics().clear()
        self.assertEqual(failure.diagnostics(), expected)

    def test_diagnostic_class_names_are_restricted(self):
        private_error = type("UserTextAsAType", (RuntimeError,), {})
        failure = describe_failure(private_error("UserTextInMessage"), None, "statistics")
        self.assertEqual(failure.exception_type, "RuntimeError")
        self.assertNotIn("UserText", repr((failure, failure.diagnostics(), asdict(failure))))

    def test_retry_classification_uses_types(self):
        for exc in (TemporaryAnalysisError(), TimeoutError()):
            failure = describe_failure(exc, None, "statistics")
            self.assertTrue(failure.retryable)
            self.assertEqual(failure.code, "temporary_failure")
        for exc in (RuntimeError("TimeoutError"), OSError("temporary"), ValueError("please retry")):
            self.assertFalse(describe_failure(exc, None, "statistics").retryable)

    def test_temporary_cause_in_wrapper(self):
        exc = RuntimeError()
        exc.__cause__ = TimeoutError()
        failure = describe_failure(exc, None, "preprocessing", 2)
        self.assertTrue(failure.retryable)
        self.assertEqual(failure.passage_number, 2)

    def test_unrelated_context_ignored(self):
        exc = RuntimeError()
        exc.__context__ = TimeoutError()
        self.assertFalse(describe_failure(exc, None, "statistics").retryable)

    def test_cyclic_causes_terminate(self):
        exc = ValueError()
        exc.__cause__ = RuntimeError()
        exc.__cause__.__cause__ = exc
        self.assertEqual(describe_failure(exc, None, "statistics").code, "statistics_failed")

    def test_consistency_takes_priority(self):
        failure = describe_failure(TimeoutError(), Location("consistency", 2), "statistics")
        self.assertEqual(failure.code, "consistency_failed")
        self.assertFalse(failure.retryable)
        self.assertEqual(failure.passage_number, 2)

    def test_operation_overrides_outer_stage(self):
        failure = describe_failure(OSError(), Location("preprocessing", model=True), "preprocessing", 1)
        self.assertEqual(failure.code, "model_unavailable")
        self.assertIsNone(failure.passage_number)
        self.assertFalse(failure.retryable)

    def test_spurious_position_discarded(self):
        self.assertIsNone(describe_failure(RuntimeError(), None, "statistics", 99).passage_number)
