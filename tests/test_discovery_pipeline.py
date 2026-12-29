"""Phase 5C integration with the installed English model and number recognisers."""

from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.phrase_filters import PhraseQuery
from analysis.preprocessing import prepare_passage
from analysis.run import prepare_run


class TestDiscoveryPipeline(TestCase):
    def test_user_comparison(self):
        run = prepare_run(["We drink green tea. We drink green tea.", "I like green tea."], check=True)
        s = calculate_run_statistics(run, check=True)
        row = s.discovery.at(2).row(("green", "tea"))
        self.assertTrue(row.repeated and row.shared)
        self.assertEqual(row.counts, (2, 1))

    def test_wording_and_lemma(self):
        run = prepare_run(["The dogs chased the cats.", "The dog chased the cat."])
        d = calculate_run_statistics(run, check=True).discovery
        self.assertNotIn(("the", "dogs"), [r.key for r in d.rows(PhraseQuery(n=2))])
        self.assertEqual(d.at(2, "normalised").row(("the", "dog")).counts, (1, 1))

    def test_excluded_spans(self):
        run = prepare_run(["red 43 blue", "red forty-three blue",
                           "red https://example.org blue", "red me@example.org blue"])
        d = calculate_run_statistics(run, check=True).discovery
        self.assertNotIn(("red", "blue"), d.at(2).masks)
        self.assertNotIn(("red", "blue"), d.at(2, "normalised").masks)
        self.assertEqual(d.at(2).union, 0)

    def test_original_spans(self):
        text = "We don’t agree. We don't agree."
        d = calculate_passage_statistics(prepare_passage(text), check=True).discovery
        cell = d.at(2).cell(("we", "don't"))
        self.assertEqual(tuple(span.extract(text) for span in cell.spans), ("We don’t", "We don't"))

    def test_list_boundaries(self):
        s = calculate_passage_statistics(prepare_passage("1. Green tea\n2. Red apples"), check=True)
        self.assertEqual(set(s.discovery.at(2).positions), {("green", "tea"), ("red", "apples")})

    def test_predefined_and_automatic(self):
        p = prepare_passage("In addition, it works. In addition, it helps.")
        s = calculate_passage_statistics(p, check=True)
        self.assertEqual(s.phrases.fixed.entry("in_addition").count, 2)
        self.assertEqual(s.discovery.at(2).cell(("in", "addition")).count, 2)
        self.assertNotIn(("addition", "it"), s.discovery.at(2).positions)

    def test_duplicate_positions_and_long_match(self):
        text = "The quick brown fox jumps over the sleeping dog."
        d = calculate_run_statistics(prepare_run([text, text]), check=True).discovery
        m = d.longest_shared(0, 1)
        assert m is not None
        self.assertIs(d.passages[0], d.passages[1])
        self.assertEqual((len(m.row.key), m.row.distinct_sources, m.row.passage_count), (9, 1, 2))

    def test_query_does_not_parse(self):
        run = prepare_run(["We all like green tea.", "They all like green tea."])
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("parsed twice")):
            s = calculate_run_statistics(run, discovery=DiscoveryConfig(3, 5), check=True)
            rows = s.discovery.rows(PhraseQuery(condensed=True))
        self.assertEqual([r.key for r in rows], [("all", "like", "green", "tea")])
