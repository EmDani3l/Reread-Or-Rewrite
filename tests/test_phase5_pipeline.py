"""End-to-end Phase 5 acceptance tests using the installed English model."""

from dataclasses import asdict
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.phrase_filters import PhraseQuery
from analysis.run import prepare_run
from analysis.statistics_consistency import check_run_statistics


class TestPhaseFivePipeline(TestCase):
    def test_mixed_writing(self):
        a = ("In today's rapidly changing world, it's important to recognise the growing "
             "influence of technology. In addition, 43% of respondents reported improvements.")
        b = "In addition, we recognise the importance of technology."
        run = prepare_run([a, b], check=True)
        s = calculate_run_statistics(run, check=True)
        first = s.passages[0]
        self.assertEqual(first.numerical.expression_count, 1)
        self.assertGreater(first.writing_habits.contractions.total, 0)
        self.assertEqual(first.spelling.british.count("recognise"), 1)
        self.assertEqual(first.phrases.fixed.entry("in_addition").count, 1)
        self.assertEqual(s.discovery.at(2).row(("in", "addition")).counts, (1, 1))
        self.assertEqual(first.grammar.parts.raw_pos.total, len(run.passages[0].tokens))

    def test_predefined_patterns_and_overlaps(self):
        a = "Rather than increasing costs, we reduced waste."
        b = "Rather than increasing costs, we improved efficiency."
        s = calculate_run_statistics(prepare_run([a + " " + b, b], check=True), check=True)
        self.assertEqual(s.passages[0].phrases.patterns.counts.count("rather_than_clause"), 2)
        self.assertEqual(s.discovery.at(4).row(("rather", "than", "increasing", "costs")).counts,
                         (2, 1))
        self.assertEqual(s.discovery.at(2).row(("rather", "than")).counts, (2, 1))

    def test_technical(self):
        a = ("The algorithm has a time complexity of O(n log n). "
             "We processed 2.5 million records at 10:30 AM.")
        run = prepare_run([a, "The algorithm runs at 15:30."], check=True)
        s = calculate_run_statistics(run, check=True)
        first = s.passages[0]
        self.assertIn("O(n log n)", run.passages[0].wording_terms)
        self.assertGreaterEqual(first.numerical.expression_count, 2)
        self.assertNotIn(("processed", "records"), first.discovery.at(2).positions)
        self.assertEqual(s.discovery.at(2).row(("the", "algorithm")).counts, (1, 1))

    def test_short_and_excluded(self):
        texts = ["43", "https://example.org", "help@example.org", "Really?!"]
        s = calculate_run_statistics(prepare_run(texts, check=True), check=True)
        self.assertEqual(s.discovery.at(2).union, 0)
        self.assertEqual([p.vocabulary.wording.total_terms for p in s.passages], [0, 0, 0, 1])

    def test_lists_paragraphs_and_highlighting(self):
        text = "1. Read the report.\n2. Read the summary.\r\n\r\nRead the report."
        run = prepare_run([text, "Read the report."], check=True)
        s = calculate_run_statistics(run, check=True)
        row = s.discovery.at(3).row(("read", "the", "report"))
        self.assertEqual(row.counts, (2, 1))
        self.assertEqual([span.extract(text) for span in row.cells[0].spans], ["Read the report"] * 2)
        self.assertEqual(s.passages[0].paragraphs.paragraph_count, 2)

    def test_split_tokens(self):
        text = "We don't agree."
        s = calculate_run_statistics(prepare_run([text, "We do not agree."]), check=True)
        g = s.passages[0].grammar
        self.assertEqual([t.span.extract(text) for t in g.parts.tokens if 1 in t.word_indices],
                         ["do", "n't"])
        self.assertEqual(g.groups.style.spans("negation")[0].extract(text), "n't")
        self.assertEqual(s.discovery.at(2).row(("we", "don't")).counts, (1, 0))

    def test_metadata_identifies_complete_pipeline(self):
        run = prepare_run(["Small cats sleep.", "Large cats sleep."], check=True)
        s = calculate_run_statistics(run, window_size=5, discovery=DiscoveryConfig(2, 10), check=True)
        self.assertEqual(s.metadata, s.passages[0].metadata)
        self.assertEqual(s.metadata.preprocessing, run.versions)
        data = asdict(s.metadata)
        self.assertTrue(data["preprocessing"]["model"])
        self.assertTrue(data["preprocessing"]["spacy"])
        self.assertEqual(data["discovery"]["max_n"], 10)

    def test_extended_originals(self):
        phrase = "The quick brown fox jumps over the sleeping dog"
        run = prepare_run([phrase + ".", phrase.lower() + "."], check=True)
        d = calculate_run_statistics(run, check=True).discovery
        m = d.longest_shared(0, 1)
        assert m is not None
        self.assertEqual(m.row.original_forms, (phrase, phrase.lower()))
        self.assertFalse(m.capped)

    def test_no_reparse(self):
        run = prepare_run(["In addition, we agree.", "In addition, we disagree."], check=True)
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            s = calculate_run_statistics(run)
            check_run_statistics(run, s)
            self.assertTrue(s.discovery.rows(PhraseQuery(condensed=True)))
            self.assertEqual(s.phrase_rows()[0].values(), (1, 1))

    def test_reordering_and_duplicates(self):
        a, b = "Cats chase mice.", "Cats chase birds."
        first = calculate_run_statistics(prepare_run([a, b]), check=True)
        other = calculate_run_statistics(prepare_run([b, a, b]), check=True)
        self.assertEqual(first.passages, (other.passages[1], other.passages[0]))
        self.assertIs(other.passages[0], other.passages[2])
        self.assertEqual(other.discovery.at(2).shared_count(0, 1), 1)
