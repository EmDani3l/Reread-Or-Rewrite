"""Full English preprocessing, statistics and comparison in the same run."""

from math import hypot
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.ngrams import DiscoveryConfig, View
from analysis.phrase_filters import PhraseQuery
from analysis.run import prepare_run
from analysis.similarity import calculate_similarity


def compare(*texts):
    run = prepare_run(texts, check=True)
    return calculate_similarity(calculate_run_statistics(run, check=True), check=True)


class TestPhraseSimilarityPipeline(TestCase):
    def test_requirements_example(self):
        s = compare("Cats chase mice.", "Cats chase birds.")
        p = s.pair(0, 1)
        self.assertEqual(p.wording.jaccard.value, 0.5)
        self.assertEqual(p.phrases.at(2).jaccard.value, 1 / 3)
        self.assertEqual(p.phrases.at(3).cosine.value, 0)
        self.assertEqual(s.phrase_matrix(4).cell(0, 1).reason, "no_ngrams_both")

    def test_numbers_and_references(self):
        s = compare("red 43 blue", "red forty-three blue", "red https://example.org blue",
                    "red me@example.org blue", "red blue")
        for i in range(4):
            p = s.pair(i, 4).phrases
            self.assertEqual(p.at(2).jaccard.reason, "no_ngrams_first")
            self.assertEqual(p.at(2, "normalised").cosine.reason, "no_ngrams_first")

    def test_list_item_boundaries(self):
        p = compare("1. Green tea\n2. Red apples", "Green tea red apples.").pair(0, 1).phrases
        v = p.at(2)
        self.assertEqual((v.shared_count, v.union_count), (2, 3))
        self.assertEqual(v.phrase(("tea", "red")).values(), (0, 1))
        self.assertEqual(p.at(3).cosine.reason, "no_ngrams_first")

    def test_lemmatisation(self):
        a = "The dogs chased the cats."
        p = compare(a, "The dog chased the cat.").pair(0, 1).phrases
        self.assertEqual(p.at(2).phrase(("the", "dogs")).values(), (1, 0))
        row = p.at(2, "normalised").phrase(("the", "dog"))
        self.assertEqual(row.values(), (1, 1))
        self.assertEqual(row.first.spans[0].extract(a), "The dogs")

    def test_original_apostrophes(self):
        a = "We don’t agree. We don't agree."
        v = compare(a, "We don't agree.").pair(0, 1).phrases.at(2)
        row = v.phrase(("we", "don't"))
        self.assertEqual(row.values(), (2, 1))
        self.assertEqual(row.first.original_forms, ("We don’t", "We don't"))

    def test_duplicate_positions(self):
        text = "The quick brown fox jumps over the sleeping dog."
        s = compare(text, "Green tea helps.", text)
        self.assertEqual(s.pair_count, 3)
        self.assertIs(s.pair(0, 1).phrases.at(2).first, s.pair(1, 2).phrases.at(2).second)
        self.assertEqual(s.phrase_matrix(5, metric="cosine").cell(0, 2).value, 1)

    def test_predefined_matches_are_separate(self):
        a = "In addition, it works. In addition, it helps."
        b = "In addition, it works."
        stats = calculate_run_statistics(prepare_run([a, b], check=True), check=True)
        self.assertEqual(stats.passages[0].phrases.fixed.entry("in_addition").count, 2)
        v = calculate_similarity(stats, check=True).pair(0, 1).phrases.at(2)
        self.assertEqual(v.phrase(("in", "addition")).values(), (2, 1))
        with self.assertRaises(KeyError):
            v.phrase(("addition", "it"))

    def test_reuse_without_model(self):
        run = prepare_run(["We all like green tea.", "They all like green tea."], check=True)
        stats = calculate_run_statistics(run, discovery=DiscoveryConfig(3, 5), check=True)
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            stats.discovery.rows(PhraseQuery(condensed=True, limit=1))
            s = calculate_similarity(stats, check=True)
            v = s.pair(0, 1).phrases.at(3)
            self.assertEqual(v.shared_count, 2)
            self.assertEqual(len(v.frequencies(FrequencyQuery(group="shared", limit=1))), 1)

    def test_against_complete_indexes(self):
        texts = ["We drink green tea. We drink green tea.", "I like green tea.",
                 "The dogs chased the cats.", "The dog chased the cat.",
                 "We don't agree.", "We do not agree."]
        stats = calculate_run_statistics(prepare_run(texts, check=True), check=True)
        s = calculate_similarity(stats, check=True)
        self.assertEqual(s.pair_count, 15)
        views: tuple[View, ...] = ("wording", "normalised")
        for pair in s.pairs:
            for view in views:
                for n in stats.discovery.config.lengths:
                    a, b = (stats.passages[i].discovery.at(n, view).positions
                            for i in (pair.positions.first, pair.positions.second))
                    v = pair.phrases.at(n, view)
                    if not a or not b:
                        self.assertFalse(v.cosine.available)
                        continue
                    keys = sorted(a.keys() | b.keys())
                    x, y = ([len(t.get(k, ())) for k in keys] for t in (a, b))
                    dot = sum(i * j for i, j in zip(x, y, strict=True))
                    self.assertAlmostEqual(v.cosine.value, dot / (hypot(*x) * hypot(*y)))
                    self.assertEqual(v.jaccard.value, len(a.keys() & b.keys()) / len(keys))
