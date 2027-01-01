"""End-to-end comparisons with the installed English model and real preprocessing."""

from unittest import TestCase
from unittest.mock import patch

from analysis.analysis_config import DEFAULT_CONFIG, AnalysisConfig
from analysis.analysis_results import AnalysisResult
from analysis.descriptive import calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.pipeline import compare
from analysis.run import prepare_run
from analysis.similarity import calculate_similarity
from analysis.similarity_consistency import check_similarity
from analysis.validation import ValidationLimits


class TestAnalysisIntegration(TestCase):
    def complete(self, *texts: str, config: AnalysisConfig = DEFAULT_CONFIG) -> AnalysisResult:
        outcome = compare(texts, config=config, check=True)
        self.assertEqual(outcome.errors, ())
        if outcome.result is None:
            self.fail("Expected a completed comparison.")
        return outcome.result

    def test_three_passages(self):
        result = self.complete("Cats chase mice.", "Cats chase birds.", "Dogs chase birds.")
        self.assertEqual(result.pair_count, 3)
        report = result.similarity
        self.assertEqual(report.matrix("wording_jaccard").percentages,
                         ((100, 50, 20), (50, 100, 50), (20, 50, 100)))
        self.assertEqual(report.pair(0, 1).phrases.at(2).jaccard.value, 1 / 3)

    def test_unavailable_numerical_comparisons(self):
        result = self.complete("43", "forty-three", "2 million", "10:30 AM")
        self.assertEqual(result.pair_count, 6)
        for pair in result.similarity.pairs:
            self.assertEqual(pair.wording.jaccard.reason, "no_vocabulary_both")
            self.assertIsNone(pair.content.jaccard.value)

    def test_reference_only_passage(self):
        result = self.complete("https://example.org", "We read books.")
        self.assertEqual(result.similarity.pair(0, 1).wording.jaccard.reason, "no_vocabulary_first")
        self.assertEqual(result.similarity.pair(1, 0).content.first_coverage.reason, "no_vocabulary_second")

    def test_apostrophes_in_evidence(self):
        text = "We don’t agree. We don't agree."
        result = self.complete(text, "We don't agree.")
        row = result.similarity.pair(0, 1).phrases.at(2).phrase(("we", "don't"))
        self.assertEqual(row.values(), (2, 1))
        self.assertEqual([s.extract(text) for s in row.first.spans], ["We don’t", "We don't"])

    def test_installed_versions(self):
        result = self.complete("The sky is blue.", "The sea is green.")
        meta = result.metadata
        for p in result.preprocessing.passages:
            self.assertEqual((meta.preprocessing.spacy, meta.preprocessing.model),
                             (p.spacy_version, p.model_version))
        self.assertIs(meta.preprocessing, result.preprocessing.versions)
        self.assertIs(meta.statistics, result.statistics.metadata)
        self.assertIs(meta.similarity, result.similarity.metadata)

    def test_maximum_ngram_and_duplicates(self):
        config = AnalysisConfig(discovery=DiscoveryConfig(2, 10), window_size=2)
        text = "The creative team analysed different colours and compared several carefully selected designs today."
        result = self.complete(text, "Green tea helps.", text, config=config)
        self.assertEqual((result.unique_passage_count, result.pair_count), (2, 3))
        self.assertEqual(result.metadata.statistics.window_size, 2)
        self.assertEqual(result.similarity.phrase_matrix(10, metric="cosine").cell(0, 2).value, 1)

    def test_threshold_and_duplicate_positions(self):
        config = AnalysisConfig(limits=ValidationLimits(short_word_count=3))
        result = self.complete("Green tea.", "Cats chase mice.", "Green tea.", config=config)
        issues = result.preprocessing.warnings
        self.assertEqual([w.passage_number for w in issues if w.code == "short"], [1, 3])
        self.assertEqual([w.passage_number for w in issues if w.code == "duplicate"], [3])

    def test_audit_after_comparison(self):
        result = self.complete("We all like green tea.", "They all like green tea.")
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            check_similarity(result.statistics, result.similarity, evidence=True)
            self.assertEqual(result.similarity.pair(1, 0).phrases.at(3).shared_count, 2)

    def test_default_matches_independent_stages(self):
        texts = ["We like the colour.", "We like the color."]
        run = prepare_run(texts)
        stats = calculate_run_statistics(run)
        report = calculate_similarity(stats)
        outcome = compare(texts)
        self.assertEqual(outcome.warnings, run.warnings)
        if outcome.result is None:
            self.fail("Expected a completed comparison.")
        self.assertEqual(outcome.result.statistics, stats)
        self.assertEqual(outcome.result.similarity, report)

    def test_preserve_paragraphs_and_offsets(self):
        text = "Green tea.\n\nBlack coffee."
        result = self.complete(text, "I drink coffee.")
        self.assertEqual(result.preprocessing.passages[0].original_text, text)
        self.assertEqual(result.statistics.passages[0].lengths.character_count, len(text))
        term = result.similarity.pair(0, 1).wording.term("coffee")
        self.assertEqual(term.first.spans[0].extract(text), "coffee")
