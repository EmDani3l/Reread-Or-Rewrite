"""Integration, reuse and corrupt-result detection without an English model."""

from dataclasses import FrozenInstanceError, replace
from typing import Any
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.phrase_filters import PhraseQuery
from analysis.run import ProcessedRun
from analysis.similarity import calculate_similarity
from analysis.similarity_consistency import SimilarityConsistencyError, check_similarity
from analysis.similarity_evidence import ComparisonInputs
from analysis.similarity_scores import SimilarityScore
from analysis.similarity_version import SIMILARITY_VERSION
from analysis.vocabulary_similarity import compare_vocabulary

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


class TestSimilarity(TestCase):
    @classmethod
    def setUpClass(cls):
        a, b, c = prepared("Cats chase mice."), prepared("Cats chase birds."), prepared("the and of")
        cls.submission = ProcessedRun((a, b, a, c), (), (), None)
        cls.stats = calculate_run_statistics(cls.submission, check=True)
        cls.s = calculate_similarity(cls.stats, check=True)

    def test_metadata(self):
        self.assertEqual(self.s.metadata.similarity_version, SIMILARITY_VERSION)
        self.assertEqual(self.s.metadata.statistics, self.stats.metadata)

    def test_original_order(self):
        self.assertEqual((self.s.passage_count, self.s.pair_count), (4, 6))
        self.assertIs(self.s.pair(0, 1), self.s.pairs[0])
        self.assertEqual(self.s.pair(0, 1).wording.jaccard.value, 0.5)

    def test_reverse_evidence(self):
        pair = self.s.pair(1, 0)
        self.assertEqual((pair.positions.first, pair.positions.second), (1, 0))
        self.assertEqual(pair.wording.term("birds").values(), (1, 0))
        self.assertEqual(pair.wording.term("mice").values(), (0, 1))

    def test_reverse_missing(self):
        v = self.s.pair(3, 0).content
        for score in (v.jaccard, v.first_coverage, v.second_coverage):
            self.assertEqual(score.reason, "no_vocabulary_first")

    def test_invalid_pairs(self):
        for i, j in ((1, 1), (4, 1), (2, -1), (True, 2)):
            with self.assertRaises(ValueError):
                self.s.pair(i, j)

    def test_invalid_run_size(self):
        for items in ((), self.stats.passages[:1], self.stats.passages * 2):
            with self.assertRaises(ValueError):
                calculate_similarity(replace(self.stats, passages=items))

    def test_incompatible_settings(self):
        a, b = self.stats.passages[:2]
        for change in (dict(window_size=4), dict(statistics_version="old"), dict(phrase_version="old")):
            bad = replace(b, metadata=replace(b.metadata, **change))
            with self.assertRaises(ValueError):
                calculate_similarity(replace(self.stats, passages=(a, bad)))

    def test_wrong_input_type(self):
        bad: Any = self.submission
        with self.assertRaises(TypeError):
            calculate_similarity(bad)

    def test_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            setattr(self.s, "pairs", ())
        terms: Any = self.s.inputs[0].wording.entries
        with self.assertRaises(TypeError):
            terms["cats"] = None

    def test_duplicates(self):
        self.assertIs(self.s.inputs[0], self.s.inputs[2])
        self.assertEqual(self.s.pair(0, 2).wording.jaccard.value, 1)
        self.assertEqual(self.s.pair(0, 1).content, self.s.pair(2, 1).content)

    def test_exact_work_counts(self):
        with patch("analysis.similarity.ComparisonInputs.build", wraps=ComparisonInputs.build) as build, \
                patch("analysis.similarity.compare_vocabulary", wraps=compare_vocabulary) as score:
            s = calculate_similarity(self.stats, check=True)
            s.pair(2, 1)
            s.matrix("content_jaccard")
        self.assertEqual(build.call_count, 3)
        self.assertEqual(score.call_count, 2 * s.pair_count)

    def test_reuses_original_entries(self):
        a = self.stats.passages[0]
        for entry in a.vocabulary.content.entries:
            self.assertIs(self.s.inputs[0].content.entries[entry.term], entry)

    def test_statistics_settings_independent(self):
        other = calculate_run_statistics(self.submission, window_size=2, discovery=DiscoveryConfig(3, 7))
        report = calculate_similarity(other, check=True)
        self.assertNotEqual(self.s.metadata, report.metadata)
        for before, after in zip(self.s.pairs, report.pairs, strict=True):
            self.assertEqual(before.positions, after.positions)
            self.assertEqual(before.wording, after.wording)
            self.assertEqual(before.content, after.content)
            self.assertNotEqual(before.phrases.config, after.phrases.config)
            for n in (3, 4, 5):
                for view in ("wording", "normalised"):
                    self.assertEqual(before.phrases.at(n, view), after.phrases.at(n, view))

    def test_display_independent(self):
        self.stats.discovery.rows(PhraseQuery(limit=1, condensed=True))
        self.s.pair(1, 0).wording.evidence(limit=1)
        self.s.matrix("wording_coverage")
        self.assertEqual(calculate_similarity(self.stats), self.s)

    def test_no_earlier_stages(self):
        with patch("analysis.run._prepare", side_effect=AssertionError("reparsed")), \
                patch("analysis.descriptive.calculate_passage_statistics",
                      side_effect=AssertionError("recalculated")):
            calculate_similarity(self.stats, check=True)

    def reject(self, **changes):
        with self.assertRaises(SimilarityConsistencyError):
            check_similarity(self.stats, replace(self.s, **changes))

    def test_bad_version(self):
        self.reject(metadata=replace(self.s.metadata, similarity_version="old"))

    def test_missing_pair(self):
        self.reject(pairs=self.s.pairs[1:])

    def test_duplicated_pair(self):
        self.reject(pairs=(self.s.pairs[0], *self.s.pairs[:-1]))

    def test_unordered_pairs(self):
        self.reject(pairs=tuple(reversed(self.s.pairs)))

    def test_wrong_inputs(self):
        self.reject(inputs=tuple(reversed(self.s.inputs)))

    def test_no_duplicate_reuse(self):
        a, b, c, d = self.s.inputs
        self.reject(inputs=(a, b, replace(c), d))

    def test_bad_count_or_score(self):
        pair = self.s.pairs[0]
        for change in (dict(shared_count=0), dict(jaccard=SimilarityScore(0.6)),
                       dict(first_coverage=SimilarityScore(1.0))):
            bad = replace(pair, wording=replace(pair.wording, **change))
            self.reject(pairs=(bad, *self.s.pairs[1:]))

    def test_bad_reason(self):
        pair = self.s.pair(0, 3)
        bad = replace(pair, content=replace(pair.content, jaccard=SimilarityScore(None, "no_vocabulary_first")))
        self.reject(pairs=(*self.s.pairs[:2], bad, *self.s.pairs[3:]))

    def test_bad_orientation(self):
        pair = self.s.pair(0, 1)
        self.reject(pairs=(replace(pair, wording=pair.wording.reversed()), *self.s.pairs[1:]))
