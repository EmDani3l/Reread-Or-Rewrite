"""Phase 5B reporting, aligned rows, evidence and consistency diagnostics."""

from dataclasses import FrozenInstanceError, replace
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.passage import TextSpan
from analysis.phrase_definitions import PHRASES, PHRASE_VERSION
from analysis.pattern_definitions import PATTERNS, PATTERN_VERSION
from analysis.phrase_statistics import comparison_rows
from analysis.run import ProcessedRun
from analysis.statistics_consistency import StatisticsConsistencyError, check_passage_statistics

if __package__:
    from .phrase_fixtures import prepared, summary
else:
    from phrase_fixtures import prepared, summary


class TestPhraseStatistics(TestCase):
    def test_versions(self):
        result = summary("We agree.")
        self.assertEqual((result.phrase_version, result.pattern_version), (PHRASE_VERSION, PATTERN_VERSION))

    def test_summary(self):
        fixed = summary("I think we agree, I think.", "I believe we agree.", "In addition, we agree.").fixed
        self.assertEqual((fixed.total, fixed.distinct), (4, 3))
        self.assertEqual(fixed.most_frequent, "i_think")
        self.assertEqual(fixed.top_category, "opinion")
        self.assertEqual(fixed.categories.count("opinion"), 3)
        self.assertEqual(fixed.categories.count("addition"), 1)
        self.assertEqual(fixed.openings.total, 3)
        self.assertEqual(fixed.sentence_coverage, 100)

    def test_unique_sentence_coverage(self):
        fixed = summary("I think I think.", "We agree.", "I think.").fixed
        e = fixed.entry("i_think")
        self.assertEqual(fixed.covered_sentences, (0, 2))
        self.assertEqual(e.sentence_coverage, 200/3)
        self.assertEqual(fixed.sentence_coverage, 200/3)
        self.assertEqual((e.count, e.opening_count), (3, 2))

    def test_cross_sentence_coverage(self):
        s = summary("It's not easy.", "It's difficult.", "We agree.").patterns
        self.assertEqual(s.entry("not_its").sentence_coverage, 200/3)
        self.assertEqual(s.covered_sentences, (0, 1))

    def test_rates_use_all_written_words(self):
        s = summary("I think 43 cats agree.", numbers=("43",)).fixed
        e = s.entry("i_think")
        self.assertEqual((e.rate(), e.rate(10), e.rate(25)), (1, 2, 5))
        self.assertEqual(s.counts.rate("i_think", 25), 5)
        self.assertEqual(s.categories.rate("opinion", 25), 5)
        self.assertEqual(e.count, 1)

    def test_distinct_pattern_variants(self):
        e = summary("It's not luck, it's work.", "It is not cost, it is quality.").patterns.entry("not_its")
        self.assertEqual(e.distinct_variants, 2)
        self.assertEqual(e.variants.count("it's not … it's"), 1)
        self.assertEqual(e.count, 2)

    def test_empty(self):
        s = summary("")
        for table in (s.fixed, s.patterns):
            self.assertEqual((table.total, table.distinct), (0, 0))
            self.assertIsNone(table.most_frequent)
            self.assertIsNone(table.top_category)
            self.assertIsNone(table.sentence_coverage)
            self.assertIsNone(table.entries[0].sentence_coverage)
            self.assertIsNone(table.entries[0].rate(10))

    def test_known_unused_and_unknown(self):
        s = summary("Hello.").fixed
        self.assertEqual(s.entry("i_think").rate(25), 0)
        self.assertEqual(s.entry("i_think").sentence_coverage, 0)
        with self.assertRaises(KeyError):
            s.entry("unregistered")

    def test_aligned_rows(self):
        a = prepared("I think we agree.")
        b = prepared("In addition, we agree.")
        run = ProcessedRun((a, b, a), (), (), None)
        result = calculate_run_statistics(run, check=True)
        rows = {r.key: r for r in result.phrase_rows()}
        self.assertEqual(set(rows), {"i_think", "in_addition"})
        self.assertEqual(rows["i_think"].values(), (1, 0, 1))
        self.assertEqual(rows["in_addition"].values(10), (0, 2.5, 0))
        self.assertIs(rows["i_think"].cells[0], rows["i_think"].cells[2])
        self.assertEqual(len(result.phrase_rows(include_unused=True)), len(PHRASES))

    def test_aligned_patterns(self):
        a = prepared("Both cats and dogs.")
        b = prepared("We agree.")
        result = calculate_run_statistics(ProcessedRun((a, b), (), (), None))
        row, = result.phrase_rows("patterns")
        self.assertEqual(row.key, "both_and")
        self.assertEqual(row.values(25), (6.25, 0))
        self.assertEqual(len(result.phrase_rows("patterns", include_unused=True)), len(PATTERNS))

    def test_incompatible_catalogues(self):
        s = summary("I think.")
        with self.assertRaises(ValueError):
            comparison_rows([s, replace(s, phrase_version="future")])

    def test_no_recalculation(self):
        s = summary("For example.")
        with patch("analysis.descriptive.calculate_phrases", side_effect=AssertionError("recalculated")):
            self.assertEqual(comparison_rows([s, s])[0].values(25), (12.5, 12.5))

    def test_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            setattr(summary("I think.").fixed.matches[0], "key", "wrong")


class TestPhraseConsistency(TestCase):
    def setUp(self):
        self.p = prepared("It's not luck, it's effort.")
        self.s = calculate_passage_statistics(self.p)
        self.t = self.s.phrases.patterns
        self.m = self.t.matches[0]

    def reject(self, **changes):
        bad = replace(self.t, **changes)
        with self.assertRaises(StatisticsConsistencyError):
            check_passage_statistics(self.p, replace(self.s, phrases=replace(self.s.phrases, patterns=bad)))

    def test_changed_indices(self):
        self.reject(matches=(replace(self.m, word_indices=(0, 2)),))

    def test_changed_anchors(self):
        self.reject(matches=(replace(self.m, anchors=(TextSpan(0, 99),)),))

    def test_changed_sections(self):
        self.reject(matches=(replace(self.m, sections=self.m.anchors),))

    def test_changed_sentence(self):
        self.reject(matches=(replace(self.m, sentence_indices=(4,)),))

    def test_changed_coverage(self):
        self.reject(covered_sentences=())

    def test_changed_frequency(self):
        self.reject(counts=replace(self.t.counts, total=42))

    def test_changed_variant(self):
        self.reject(matches=(replace(self.m, variant="wrong"),))
