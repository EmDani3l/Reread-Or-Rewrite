"""Exercise the public API with deterministic annotations and the actual scoring stages."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import call, patch

from analysis.analysis_config import AnalysisConfig
from analysis.consistency import check_consistency
from analysis.descriptive import calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.pipeline import compare
from analysis.pipeline_consistency import check_pipeline
from analysis.run import PreprocessingError, prepare_run
from analysis.similarity import calculate_similarity
from analysis.similarity_consistency import check_similarity
from analysis.statistics_consistency import check_run_statistics
from analysis.validation import ValidationLimits, validate_run

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def annotated(text: str):
    # The fixture has no recognised numbers. Supply the corresponding empty analysis.
    numbers: Any = SimpleNamespace(expressions=())
    return replace(prepared(text), spacy_version="test", model_version="english-test",
                   numerical_analysis=numbers)


class TestPipelineValidation(TestCase):
    def test_invalid_submissions_do_not_start_work(self):
        with patch("analysis.run._prepare") as prepare, \
                patch("analysis.pipeline.calculate_run_statistics") as stats, \
                patch("analysis.pipeline.calculate_similarity") as similarity:
            for value in (None, "ab", {"a": "b"}, {"a", "b"}, [], ["only"], ["a"] * 7,
                          [None, 42], ["", "green"], ["   ", "red"], ["!", "blue"]):
                outcome = compare(value, check=True)
                self.assertIsNone(outcome.result)
                self.assertFalse(outcome.is_successful)
                self.assertTrue(outcome.has_errors)
                self.assertEqual(outcome.errors, validate_run(value).errors)
            prepare.assert_not_called()
            stats.assert_not_called()
            similarity.assert_not_called()

    def test_generator_is_not_consumed(self):
        values = iter(["green", "blue"])
        self.assertEqual(compare(values).errors[0].code, "invalid_run")
        self.assertEqual(next(values), "green")

    def test_multiple_errors_and_duplicate_warning(self):
        outcome = compare(["green", "green", None, " ", "..."])
        self.assertEqual([(e.code, e.passage_number) for e in outcome.errors],
                         [("invalid_type", 3), ("empty", 4), ("no_text", 5)])
        self.assertTrue(outcome.has_warnings)
        self.assertEqual([(w.code, w.passage_number) for w in outcome.warnings], [("duplicate", 2)])

    def test_custom_limits_stop_before_preparation(self):
        config = AnalysisConfig(limits=ValidationLimits(max_passages=2, max_characters=4,
                                                        max_total_characters=6))
        with patch("analysis.run._prepare") as prepare:
            for texts, code in ((["red", "tan", "cat"], "passage_count"),
                                (["green", "x"], "too_long"), (["red", "blue"], "total_too_long")):
                self.assertEqual(compare(texts, config=config).errors[0].code, code)
            prepare.assert_not_called()

    def test_existing_limits(self):
        for texts, code in ((["a" * 50001, "b"], "too_long"),
                            (["a" * 50000] * 3 + ["b"], "total_too_long")):
            self.assertEqual(compare(texts).errors[0].code, code)


class TestAnalysisPipeline(TestCase):
    def setUp(self):
        worker = patch("analysis.run._prepare", side_effect=annotated)
        self.prepare = worker.start()
        self.addCleanup(worker.stop)
        self.texts = ["Cats chase mice.", "Cats chase birds."]

    def test_requirements_example(self):
        outcome = compare(self.texts)
        self.assertTrue(outcome.is_successful)
        self.assertFalse(outcome.has_errors)
        self.assertTrue(outcome.has_warnings)
        result = outcome.result
        assert result is not None
        self.assertIs(outcome.warnings, result.preprocessing.warnings)
        pair = result.similarity.pair(0, 1)
        self.assertEqual(pair.wording.jaccard.value, 0.5)
        self.assertAlmostEqual(pair.wording.cosine.value, 2 / 3)
        self.assertEqual(pair.phrases.at(2).jaccard.value, 1 / 3)

    def test_tuple_and_list(self):
        self.assertEqual(compare(self.texts), compare(tuple(self.texts)))

    def test_unchanged_originals(self):
        texts = ["  Green\ttea!  ", "green tea", "Green tea", "green tea "]
        result = compare(texts, check=True).result
        assert result is not None
        self.assertEqual([p.original_text for p in result.preprocessing.passages], texts)
        self.assertEqual(result.unique_passage_count, 4)
        self.assertEqual(result.total_character_count, sum(map(len, texts)))

    def test_snapshot(self):
        texts = self.texts[:]

        def process(text):
            texts.clear()
            return annotated(text)

        self.prepare.side_effect = process
        result = compare(texts, check=True).result
        assert result is not None
        self.assertEqual([p.original_text for p in result.preprocessing.passages], self.texts)

    def test_duplicate_reuse(self):
        a, b = self.texts
        result = compare([a, b, a], check=True).result
        assert result is not None
        self.assertEqual(self.prepare.call_args_list, [call(a), call(b)])
        self.assertEqual((result.passage_count, result.pair_count, result.unique_passage_count), (3, 3, 2))
        self.assertEqual(result.total_word_count, 9)
        self.assertIs(result.preprocessing.passages[0], result.preprocessing.passages[2])
        self.assertIs(result.statistics.passages[0], result.statistics.passages[2])
        self.assertIs(result.similarity.inputs[0], result.similarity.inputs[2])
        self.assertEqual(result.similarity.pair(0, 2).wording.jaccard.value, 1)

    def test_duplicate_warning_positions(self):
        a, b = self.texts
        warnings = compare([a, b, a, b]).warnings
        self.assertEqual([w.passage_number for w in warnings if w.code == "duplicate"], [3, 4])
        self.assertEqual([w.passage_number for w in warnings if w.code == "short"], [1, 2, 3, 4])

    def test_six_positions(self):
        result = compare(self.texts * 3, check=True).result
        assert result is not None
        self.assertEqual((result.passage_count, result.pair_count), (6, 15))
        self.assertEqual(len(result.similarity.matrix("content_cosine").scores), 6)

    def test_custom_settings(self):
        config = AnalysisConfig(limits=ValidationLimits(short_word_count=3), window_size=2,
                                discovery=DiscoveryConfig(3, 3))
        outcome = compare(self.texts, config=config, check=True)
        self.assertFalse(outcome.has_warnings)
        result = outcome.result
        assert result is not None
        self.assertIs(result.metadata.config, config)
        self.assertEqual(result.statistics.passages[0].vocabulary.wording.mattr.window_count, 2)
        self.assertEqual(result.similarity.pair(0, 1).phrases.at(3).jaccard.value, 0)
        with self.assertRaises(ValueError):
            result.similarity.phrase_matrix(2)

    def test_defaults_unchanged_after_custom_run(self):
        compare(self.texts, config=AnalysisConfig(window_size=1, discovery=DiscoveryConfig(7, 8)))
        result = compare(self.texts).result
        assert result is not None
        self.assertEqual(result.metadata.config, AnalysisConfig())

    def test_unavailable_metrics_are_success(self):
        outcome = compare(["the and of", "of the and"], check=True)
        result = outcome.result
        assert result is not None
        self.assertTrue(outcome.is_successful)
        self.assertIn("no_content", [w.code for w in outcome.warnings])
        pair = result.similarity.pair(0, 1)
        self.assertEqual(pair.content.cosine.reason, "no_vocabulary_both")
        self.assertEqual(pair.phrases.at(4).jaccard.reason, "no_ngrams_both")
        self.assertEqual(pair.wording.cosine.value, 1)

    def test_calls_once_and_reuses_stage_outputs(self):
        run = prepare_run(self.texts)
        stats = calculate_run_statistics(run)
        scores = calculate_similarity(stats)
        with patch("analysis.pipeline.prepare_run", return_value=run) as prep, \
                patch("analysis.pipeline.calculate_run_statistics", return_value=stats) as summarize, \
                patch("analysis.pipeline.calculate_similarity", return_value=scores) as score:
            result = compare(self.texts).result
        assert result is not None
        config = AnalysisConfig()
        prep.assert_called_once_with(tuple(self.texts), limits=config.limits, check=False)
        summarize.assert_called_once_with(run, window_size=25, discovery=config.discovery, check=False)
        score.assert_called_once_with(stats, check=False)
        self.assertIs(result.preprocessing, run)
        self.assertIs(result.statistics, stats)
        self.assertIs(result.similarity, scores)
        self.assertIs(result.metadata.similarity, scores.metadata)
        self.assertIs(result.metadata.statistics, stats.metadata)
        self.assertIs(result.metadata.preprocessing, run.versions)

    def test_validate_once(self):
        with patch("analysis.run.validate_run", wraps=validate_run) as validate:
            compare(self.texts, check=True)
        validate.assert_called_once()

    def test_standard_checks_propagate(self):
        with patch("analysis.run.check_consistency", wraps=check_consistency) as prep, \
                patch("analysis.descriptive.check_run_statistics", wraps=check_run_statistics) as stats, \
                patch("analysis.similarity_consistency.check_similarity", wraps=check_similarity) as scores, \
                patch("analysis.pipeline.check_pipeline", wraps=check_pipeline) as assembled, \
                patch("analysis.similarity_audit.audit_evidence", side_effect=AssertionError("deep audit")):
            compare(self.texts * 2, check=True)
        self.assertEqual((prep.call_count, stats.call_count, scores.call_count, assembled.call_count),
                         (2, 1, 1, 1))

    def test_default_is_lazy(self):
        with patch("analysis.run.check_consistency", side_effect=AssertionError("checked")), \
                patch("analysis.descriptive.check_run_statistics", side_effect=AssertionError("checked")), \
                patch("analysis.pipeline.check_pipeline", side_effect=AssertionError("checked")), \
                patch("analysis.similarity.SimilarityReport.matrix", side_effect=AssertionError("matrix")), \
                patch("analysis.similarity.SimilarityReport.phrase_matrix", side_effect=AssertionError("matrix")), \
                patch("analysis.ngram_statistics.NGramIndex.cell", side_effect=AssertionError("cell")), \
                patch("analysis.similarity_evidence.term_evidence", side_effect=AssertionError("term")):
            self.assertTrue(compare(self.texts).is_successful)

    def test_equivalence_to_three_calls(self):
        for window, bounds in ((25, (2, 5)), (3, (2, 10)), (1, (4, 4))):
            config = AnalysisConfig(window_size=window, discovery=DiscoveryConfig(*bounds))
            inputs = self.texts + ["Green tea is good.", self.texts[0]]
            run = prepare_run(inputs, limits=config.limits)
            stats = calculate_run_statistics(run, window_size=window, discovery=config.discovery)
            similarity = calculate_similarity(stats)
            result = compare(inputs, config=config, check=True).result
            assert result is not None
            self.assertEqual((result.preprocessing, result.statistics, result.similarity),
                             (run, stats, similarity))

    def test_failure_propagates(self):
        self.prepare.side_effect = RuntimeError("internal data")
        with patch("analysis.pipeline.calculate_run_statistics") as stats, \
                self.assertRaises(PreprocessingError):
            compare(self.texts)
        stats.assert_not_called()

    def test_statistics_failure_does_not_score(self):
        with patch("analysis.pipeline.calculate_run_statistics", side_effect=RuntimeError("stats")), \
                patch("analysis.pipeline.calculate_similarity") as score, self.assertRaises(RuntimeError):
            compare(self.texts)
        score.assert_not_called()

    def test_no_cross_run_cache(self):
        a = compare(self.texts)
        b = compare(self.texts)
        self.assertEqual(a, b)
        self.assertIsNot(a.result, b.result)
        self.assertEqual(self.prepare.call_count, 4)
