"""Integration checks for the installed English model and numerical recognisers."""

from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.preprocessing import prepare_passage
from analysis.run import prepare_run
from analysis.statistics_version import STATISTICS_VERSION


class TestGrammarPipeline(TestCase):
    def test_complete_run(self):
        run = prepare_run(["The large building stood nearby.", "I think we should leave."], check=True)
        report = calculate_run_statistics(run, check=True)
        self.assertEqual(report.metadata.statistics_version, STATISTICS_VERSION)
        for p, s in zip(run.passages, report.passages, strict=True):
            self.assertEqual(s.metadata.preprocessing, run.versions)
            self.assertEqual(s.lengths.word_count, p.word_count)
            self.assertEqual(s.vocabulary.wording.total_terms, len(p.wording_terms))
            self.assertEqual(s.grammar.sentences.opening_pos.total, len(p.sentences))

    def test_contraction_maps_to_source(self):
        text = "We don't agree."
        p = prepare_passage(text)
        g = calculate_passage_statistics(p, check=True).grammar
        self.assertEqual([t.span.extract(text) for t in g.parts.tokens if 1 in t.word_indices],
                         ["do", "n't"])
        self.assertEqual(g.groups.style.count("negation"), 1)
        self.assertEqual(g.parts.pos.word_count, 3)

    def test_references(self):
        p = prepare_passage("Read https://example.org or contact help@example.org.")
        s = calculate_passage_statistics(p, check=True)
        indices = set(s.lengths.reference_word_indices)
        self.assertEqual(len(indices), 2)
        covered = [t for t in s.grammar.parts.tokens if indices.intersection(t.word_indices)]
        self.assertTrue(covered)
        self.assertTrue(all(t.exclusion == "reference" for t in covered))

    def test_numbers_only(self):
        run = prepare_run(["43", "forty-three", "10:30", "15:30"])
        for s in calculate_run_statistics(run, check=True).passages:
            self.assertEqual(s.grammar.parts.pos.total, 0)
            self.assertIsNone(s.grammar.composition.lexical_density)
            self.assertEqual(s.grammar.sentences.opening_pos.count("NUM"), 1)

    def test_numeric_and_list_openings(self):
        p = prepare_passage("1. Read the report.\n2. Read the summary.")
        g = calculate_passage_statistics(p, check=True).grammar
        self.assertEqual(g.sentences.opening_words.count("read"), 2)
        self.assertGreaterEqual(g.parts.excluded.count("list_marker"), 2)

    def test_all_model_tags_preserved(self):
        p = prepare_passage("“Really?!” she asked.\n\nCats sleep — sometimes.")
        parts = calculate_passage_statistics(p, check=True).grammar.parts
        self.assertEqual(dict(parts.raw_pos.counts), Counter(t.pos or "X" for t in p.tokens))
        self.assertEqual(parts.pos.total + parts.excluded.total, len(p.tokens))
        self.assertEqual(tuple(t.span for t in parts.tokens), tuple(t.span for t in p.tokens))

    def test_adjective_evidence(self):
        p = prepare_passage("The small red car passed a large blue truck.")
        s = calculate_passage_statistics(p, check=True)
        expected = [t.span for t in p.tokens if t.pos == "ADJ"]
        self.assertTrue(expected)
        self.assertCountEqual([span for _, spans in s.grammar.adjectives.forms.rows for span in spans],
                              expected)

    def test_sentence_counts(self):
        p = prepare_passage("We read books. The book was interesting.\n\nThey agreed.")
        g = calculate_passage_statistics(p, check=True).grammar
        for summary in g.sentences.categories:
            self.assertEqual(summary.counts.count, len(p.sentences))
            self.assertEqual(sum(summary.counts.values) + summary.unassigned,
                             g.parts.pos.count(summary.pos))

    def test_shared_results(self):
        run = prepare_run(["We write.", "They read.", "We write."])
        a, b, c = calculate_run_statistics(run, check=True).passages
        self.assertIs(a.grammar, c.grammar)
        self.assertIsNot(a.grammar, b.grammar)

    def test_no_reparsing_or_window_dependency(self):
        p = prepare_passage("They may write more carefully.")
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            a = calculate_passage_statistics(p, window_size=2, check=True)
            b = calculate_passage_statistics(p, window_size=25)
        self.assertEqual(a.grammar, b.grammar)
        self.assertEqual(a.grammar.groups.modals.count("may"), 1)
