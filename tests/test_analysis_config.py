"""Configuration, validation boundaries and version contracts for the unified pipeline."""

from dataclasses import FrozenInstanceError, replace
from typing import Any
from unittest import TestCase
from unittest.mock import patch

from analysis.analysis_config import DEFAULT_CONFIG, AnalysisConfig
from analysis.analysis_version import ANALYSIS_VERSION, AnalysisMetadata
from analysis.lexical_diversity import DEFAULT_WINDOW_SIZE
from analysis.ngrams import DiscoveryConfig
from analysis.pipeline import compare
from analysis.similarity_version import SIMILARITY_VERSION, SimilarityMetadata
from analysis.statistics_version import STATISTICS_VERSION, StatisticsMetadata
from analysis.validation import DEFAULT_LIMITS, ValidationLimits
from analysis.version import PREPROCESSING_VERSION, PreprocessingVersions


class TestAnalysisConfig(TestCase):
    def test_defaults(self):
        config = AnalysisConfig()
        self.assertEqual(config, DEFAULT_CONFIG)
        self.assertEqual(config.limits, DEFAULT_LIMITS)
        self.assertEqual(config.window_size, DEFAULT_WINDOW_SIZE)
        self.assertEqual(config.discovery, DiscoveryConfig(2, 5))

    def test_custom_settings(self):
        limits = ValidationLimits(max_passages=3, max_characters=150, max_total_characters=200,
                                  short_word_count=5)
        config = AnalysisConfig(limits=limits, window_size=1, discovery=DiscoveryConfig(10, 10))
        self.assertIs(config.limits, limits)
        self.assertEqual((config.window_size, tuple(config.discovery.lengths)), (1, (10,)))
        self.assertEqual(DEFAULT_CONFIG, AnalysisConfig())

    def test_frozen(self):
        for item, name in ((DEFAULT_CONFIG, "limits"), (DEFAULT_CONFIG.discovery, "min_n"),
                           (DEFAULT_CONFIG.limits, "max_passages")):
            with self.assertRaises(FrozenInstanceError):
                setattr(item, name, 4)

    def test_window(self):
        invalid: tuple[Any, ...] = (True, False, 0, -1, 2.5, "25", None)
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                AnalysisConfig(window_size=value)

    def test_max_passages(self):
        for n in (2, 6):
            self.assertEqual(AnalysisConfig(limits=ValidationLimits(max_passages=n)).limits.max_passages, n)
        with self.assertRaises(ValueError):
            AnalysisConfig(limits=ValidationLimits(max_passages=7))

    def test_integer_limits(self):
        bad: tuple[Any, ...] = ({"max_passages": 3.0}, {"max_characters": True},
                                {"max_total_characters": 25.5}, {"short_word_count": True})
        for options in bad:
            with self.subTest(options=options), self.assertRaises(ValueError):
                AnalysisConfig(limits=ValidationLimits(**options))

    def test_wrong_types(self):
        bad: Any = {}
        with self.assertRaises(TypeError):
            AnalysisConfig(limits=bad)
        with self.assertRaises(TypeError):
            AnalysisConfig(discovery=bad)

    def test_invalid_arguments_before_work(self):
        bad: Any = None
        with patch("analysis.pipeline.prepare_run") as stage:
            with self.assertRaises(TypeError):
                compare(["green", "blue"], config=bad)
            with self.assertRaises(TypeError):
                compare(["green", "blue"], check=bad)
            stage.assert_not_called()

    def test_developer_options_only(self):
        for key in ("category", "unit", "note", "username", "run_name", "sort", "page"):
            options: Any = {key: "unused"}
            with self.assertRaises(TypeError):
                AnalysisConfig(**options)


class TestAnalysisMetadata(TestCase):
    def setUp(self):
        self.versions = PreprocessingVersions("3.8.test", "en-test", "token-test", "punctuation-test")
        self.stats = StatisticsMetadata(preprocessing=self.versions)
        self.sim = SimilarityMetadata(self.stats)
        self.meta = AnalysisMetadata(DEFAULT_CONFIG, self.sim)

    def test_version_properties(self):
        self.assertEqual(ANALYSIS_VERSION, "1.0.0")
        self.assertEqual(self.meta.analysis_version, ANALYSIS_VERSION)
        self.assertEqual(self.meta.preprocessing_version, PREPROCESSING_VERSION)
        self.assertEqual(self.meta.statistics_version, STATISTICS_VERSION)
        self.assertEqual(self.meta.similarity_version, SIMILARITY_VERSION)

    def test_metadata_reuse(self):
        self.assertIs(self.meta.config, DEFAULT_CONFIG)
        self.assertIs(self.meta.similarity, self.sim)
        self.assertIs(self.meta.statistics, self.stats)
        self.assertIs(self.meta.preprocessing, self.versions)
        self.assertEqual(self.meta.preprocessing.model, "en-test")
        self.assertEqual(self.meta.preprocessing.spacy, "3.8.test")

    def test_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            setattr(self.meta, "analysis_version", "wrong")

    def test_missing_versions(self):
        with self.assertRaises(ValueError):
            AnalysisMetadata(DEFAULT_CONFIG, SimilarityMetadata(StatisticsMetadata()))
        for name in ("linguistic", "punctuation", "spacy", "model"):
            versions = replace(self.versions, **{name: ""})
            with self.assertRaises(ValueError):
                AnalysisMetadata(DEFAULT_CONFIG, SimilarityMetadata(replace(self.stats, preprocessing=versions)))

    def test_inconsistent_versions(self):
        for field in ("statistics_version", "phrase_version", "pattern_version"):
            bad = replace(self.stats, **{field: "wrong"})
            with self.assertRaises(ValueError):
                AnalysisMetadata(DEFAULT_CONFIG, SimilarityMetadata(bad))
        with self.assertRaises(ValueError):
            AnalysisMetadata(DEFAULT_CONFIG, replace(self.sim, similarity_version="wrong"))
        versions = replace(self.versions, preprocessing="wrong")
        with self.assertRaises(ValueError):
            AnalysisMetadata(DEFAULT_CONFIG, SimilarityMetadata(replace(self.stats, preprocessing=versions)))

    def test_inconsistent_settings(self):
        for config in (AnalysisConfig(window_size=7), AnalysisConfig(discovery=DiscoveryConfig(2, 10))):
            with self.assertRaises(ValueError):
                AnalysisMetadata(config, self.sim)
