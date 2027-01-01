"""Optional evidence diagnostics and deliberate damage to completed reports."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import PropertyMock, patch

from analysis.descriptive import calculate_run_statistics
from analysis.ngram_statistics import NGramIndex, PhraseCell
from analysis.passage import TextSpan
from analysis.phrase_similarity import PhraseEvidence
from analysis.run import ProcessedRun
from analysis.similarity import calculate_similarity
from analysis.similarity_consistency import SimilarityConsistencyError, check_similarity
from analysis.similarity_evidence import EvidenceRow, TermEvidence
from analysis.similarity_scores import SimilarityScore

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


class TestSimilarityAudit(TestCase):
    def setUp(self):
        texts = (prepared("Red red green tea.", "Red green tea."), prepared("Green tea and red."))
        self.stats = calculate_run_statistics(ProcessedRun(texts, (), (), None))
        self.report = calculate_similarity(self.stats)
        self.pair = self.report.pairs[0]

    def reject(self, report=None):
        with self.assertRaises(SimilarityConsistencyError):
            check_similarity(self.stats, self.report if report is None else report, evidence=True)

    def test_deep_check(self):
        check_similarity(self.stats, self.report, evidence=True)
        self.assertEqual(self.report, calculate_similarity(self.stats))

    def test_no_evidence_by_default(self):
        with patch.object(NGramIndex, "cell", side_effect=AssertionError("eager phrase")), \
                patch("analysis.similarity_evidence.term_evidence", side_effect=AssertionError("eager term")):
            check_similarity(self.stats, self.report)
            calculate_similarity(self.stats, check=True)

    def test_empty_disjoint_and_duplicate(self):
        a = prepared("the and of")
        items = (a, a, prepared(""), prepared("green tea"), prepared("43", numbers=("43",)))
        stats = calculate_run_statistics(ProcessedRun(items, (), (), None))
        check_similarity(stats, calculate_similarity(stats), evidence=True)

    def test_compound_and_overlapping_positions(self):
        a = prepared("red-red red-red go go go go")
        b = prepared("go go red red")
        stats = calculate_run_statistics(ProcessedRun((a, b), (), (), None))
        check_similarity(stats, calculate_similarity(stats), evidence=True)

    def test_occurrence_total(self):
        wording = self.stats.passages[0].vocabulary.wording
        object.__setattr__(wording, "occurrence_word_indices", ())
        with self.assertRaises(SimilarityConsistencyError):
            check_similarity(self.stats, self.report)

    def test_wrong_term_link_with_correct_frequency(self):
        entry = self.pair.wording.first.entries["red"]
        object.__setattr__(entry, "word_indices", (0, 1, 2))
        self.reject()

    def test_wrong_original_forms(self):
        entry = self.pair.wording.first.entries["red"]
        object.__setattr__(entry, "original_forms", (("invented", 3),))
        self.reject()

    def test_invalid_word_span(self):
        word = self.pair.wording.first.source.words[0]
        object.__setattr__(word, "span", TextSpan(0, 5000))
        self.reject()

    def test_bad_term_highlight(self):
        with patch.object(TermEvidence, "spans", new_callable=PropertyMock, return_value=()):
            self.reject()

    def test_bad_phrase_highlight(self):
        with patch.object(PhraseCell, "spans", new_callable=PropertyMock, return_value=()):
            self.reject()

    def test_bad_phrase_positions(self):
        idx = self.pair.phrases.at(2).first.index
        positions = dict(idx.positions)
        positions[("green", "tea")] = (0, 1)
        object.__setattr__(idx, "positions", positions)
        self.reject()

    def test_wrong_word_product(self):
        with patch.object(EvidenceRow, "product", new_callable=PropertyMock, return_value=0):
            self.reject()

    def test_wrong_word_contribution(self):
        for name in ("contribution", "contribution_points", "contribution_share"):
            with self.subTest(name=name), patch.object(EvidenceRow, name, new_callable=PropertyMock,
                                                       return_value=0):
                self.reject()

    def test_wrong_phrase_contribution(self):
        with patch.object(PhraseEvidence, "contribution_share", new_callable=PropertyMock, return_value=None):
            self.reject()

    def test_wrong_rates_and_differences(self):
        with patch.object(EvidenceRow, "difference", return_value=0):
            self.reject()
        with patch.object(PhraseEvidence, "absolute_difference", return_value=-1):
            self.reject()
        with patch.object(PhraseCell, "rate", return_value=0):
            self.reject()

    def test_coverage_above_mathematical_limit(self):
        # Within ordinary floating tolerance, but Jaccard cannot exceed first coverage.
        a = prepared("red green blue")
        s = calculate_run_statistics(ProcessedRun((a, prepared("red green")), (), (), None))
        r = calculate_similarity(s)
        p = r.pairs[0]
        bad = replace(p.wording, first_coverage=SimilarityScore(2 / 3 - 1e-14))
        with self.assertRaises(SimilarityConsistencyError):
            check_similarity(s, replace(r, pairs=(replace(p, wording=bad),)))

    def test_inexact_identity(self):
        a = prepared("red green blue")
        s = calculate_run_statistics(ProcessedRun((a, a), (), (), None))
        r = calculate_similarity(s)
        p = r.pairs[0]
        for field in ("jaccard", "first_coverage", "second_coverage"):
            view = replace(p.wording, **{field: SimilarityScore(1 - 1e-14)})
            with self.assertRaises(SimilarityConsistencyError):
                check_similarity(s, replace(r, pairs=(replace(p, wording=view),)))

    def test_asymmetric_shared_counts(self):
        table = self.stats.discovery.at(2)
        object.__setattr__(table, "pair_counts", (table.pair_counts[0], (99, 99)))
        self.reject()

    def test_malformed_index_dimensions(self):
        table = self.stats.discovery.at(2)
        object.__setattr__(table, "pair_counts", (*table.pair_counts, (0, 0)))
        self.reject()

    def test_wrong_source_in_phrase_index(self):
        v = self.pair.phrases.at(2)
        object.__setattr__(v.first.index, "source", v.second.index.source)
        self.reject()

    def test_malformed_report_does_not_echo_text(self):
        with patch.object(TermEvidence, "rate", side_effect=ValueError("Red red green tea.")):
            with self.assertRaises(SimilarityConsistencyError) as ctx:
                check_similarity(self.stats, self.report, evidence=True)
        self.assertNotIn("Red red green tea.", str(ctx.exception))
