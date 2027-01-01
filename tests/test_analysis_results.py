"""Integrity of completed runs, validation outcomes and cross-stage references."""

from dataclasses import FrozenInstanceError, replace
from typing import Any
from unittest import TestCase

from analysis.analysis_config import DEFAULT_CONFIG, AnalysisConfig
from analysis.analysis_results import AnalysisOutcome, AnalysisResult
from analysis.analysis_version import AnalysisMetadata
from analysis.descriptive import calculate_run_statistics
from analysis.pipeline_consistency import PipelineConsistencyError, check_pipeline
from analysis.run import ProcessedRun
from analysis.similarity import calculate_similarity
from analysis.validation import Issue, ValidationLimits
from analysis.version import PreprocessingVersions

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def example():
    a, b = (replace(prepared(t), spacy_version="test", model_version="english")
            for t in ("green tea", "black tea"))
    run = ProcessedRun((a, b, a), (), (Issue("duplicate", "Duplicate.", 3),),
                       PreprocessingVersions.from_passage(a))
    stats = calculate_run_statistics(run)
    report = calculate_similarity(stats)
    return AnalysisResult(run, stats, report, AnalysisMetadata(DEFAULT_CONFIG, report.metadata))


class TestAnalysisResults(TestCase):
    def setUp(self):
        self.r = example()
        self.run_data = self.r.preprocessing
        self.texts = ("green tea", "black tea", "green tea")

    def check(self, result):
        check_pipeline(result, self.texts, config=DEFAULT_CONFIG)

    def test_complete(self):
        self.check(self.r)
        self.assertEqual(self.r.total_character_count, sum(map(len, self.texts)))
        self.assertEqual(self.r.total_word_count, 6)
        self.assertEqual(self.r.analysis_version, self.r.metadata.analysis_version)
        self.assertEqual(self.r.passage_count, 3)
        self.assertEqual(self.r.unique_passage_count, 2)
        self.assertEqual(self.r.pair_count, 3)

    def test_immutable(self):
        outcome = AnalysisOutcome(self.r, warnings=self.run_data.warnings)
        for obj, field in ((self.r, "statistics"), (outcome, "errors"), (outcome, "result")):
            with self.assertRaises(FrozenInstanceError):
                setattr(obj, field, None)

    def test_repr_omits_passages(self):
        self.assertNotIn(self.texts[0], repr(self.r))
        self.assertNotIn(self.texts[1], repr(AnalysisOutcome(self.r, warnings=self.run_data.warnings)))

    def test_reject_validation_failure_without_error(self):
        with self.assertRaises(ValueError):
            AnalysisOutcome(None, warnings=self.run_data.warnings)

    def test_reject_success_with_error(self):
        with self.assertRaises(ValueError):
            AnalysisOutcome(self.r, (Issue("empty", "Empty.", 2),), self.run_data.warnings)

    def test_reject_missing_warnings(self):
        with self.assertRaises(ValueError):
            AnalysisOutcome(self.r)

    def test_invalid_issues(self):
        invalid: tuple[Any, ...] = ([Issue("empty", "Empty.")], ("bad",), None)
        for issues in invalid:
            with self.assertRaises(TypeError):
                AnalysisOutcome(None, errors=issues)

    def test_invalid_result_type(self):
        value: Any = self.run_data
        with self.assertRaises(TypeError):
            AnalysisOutcome(value)
        with self.assertRaises(TypeError):
            replace(self.r, similarity=value)

    def test_invalid_preprocessing(self):
        bad = replace(self.run_data, errors=(Issue("empty", "Empty."),))
        with self.assertRaises(ValueError):
            replace(self.r, preprocessing=bad)

    def test_incompatible_limits(self):
        for limits in (ValidationLimits(max_passages=2), ValidationLimits(max_characters=8),
                       ValidationLimits(max_total_characters=26)):
            meta = replace(self.r.metadata, config=AnalysisConfig(limits=limits))
            with self.assertRaises(ValueError):
                replace(self.r, metadata=meta)

    def test_mismatched_stage_counts(self):
        stats, report = self.r.statistics, self.r.similarity
        with self.assertRaises(ValueError):
            replace(self.r, statistics=replace(stats, passages=stats.passages[:-1]))
        with self.assertRaises(ValueError):
            replace(self.r, similarity=replace(report, inputs=report.inputs[:-1]))
        with self.assertRaises(ValueError):
            replace(self.r, similarity=replace(report, pairs=report.pairs[:-1]))

    def test_unrelated_metadata(self):
        other = example()
        self.assertEqual(other.metadata, self.r.metadata)
        with self.assertRaises(ValueError):
            replace(self.r, metadata=other.metadata)

    def test_unrelated_evidence(self):
        report = replace(self.r.similarity, inputs=example().similarity.inputs)
        with self.assertRaises(ValueError):
            replace(self.r, similarity=report)

    def test_wrong_passage_order(self):
        a, b, c = self.run_data.passages
        with self.assertRaises(ValueError):
            replace(self.r, preprocessing=replace(self.run_data, passages=(b, a, c)))

    def test_unexpected_inputs(self):
        with self.assertRaises(PipelineConsistencyError):
            check_pipeline(self.r, ("green tea", "Black tea", "green tea"), config=DEFAULT_CONFIG)
        with self.assertRaises(PipelineConsistencyError):
            check_pipeline(self.r, self.texts[:2], config=DEFAULT_CONFIG)

    def test_unexpected_config(self):
        with self.assertRaises(PipelineConsistencyError):
            check_pipeline(self.r, self.texts, config=AnalysisConfig(window_size=4))

    def test_inconsistent_model(self):
        a, b, c = self.run_data.passages
        run = replace(self.run_data, passages=(a, replace(b, model_version="other"), c))
        with self.assertRaises(PipelineConsistencyError):
            self.check(replace(self.r, preprocessing=run))

    def test_invalid_warning_position(self):
        run = replace(self.run_data, warnings=(Issue("short", "Short.", 4),))
        with self.assertRaises(PipelineConsistencyError):
            self.check(replace(self.r, preprocessing=run))

    def test_duplicate_identity(self):
        a, b, c = self.run_data.passages
        run = replace(self.run_data, passages=(a, b, replace(c)))
        with self.assertRaises(PipelineConsistencyError):
            self.check(replace(self.r, preprocessing=run))

    def test_wrong_discovery_order(self):
        stats = self.r.statistics
        a, b, c = stats.discovery.passages
        bad = replace(stats, discovery=replace(stats.discovery, passages=(a, c, b)))
        with self.assertRaises(PipelineConsistencyError):
            self.check(replace(self.r, statistics=bad))

    def test_reversed_pairs(self):
        report = self.r.similarity
        bad = replace(report, pairs=tuple(reversed(report.pairs)))
        with self.assertRaises(PipelineConsistencyError):
            self.check(replace(self.r, similarity=bad))

    def test_reversed_vocabulary(self):
        report = self.r.similarity
        first, *rest = report.pairs
        bad = replace(report, pairs=(replace(first, wording=first.wording.reversed()), *rest))
        with self.assertRaises(PipelineConsistencyError):
            self.check(replace(self.r, similarity=bad))
