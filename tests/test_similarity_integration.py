"""Run the final similarity checks with the installed English model and numeric rules."""

from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.ngrams import DiscoveryConfig
from analysis.run import prepare_run
from analysis.similarity import calculate_similarity
from analysis.similarity_consistency import check_similarity
from benchmarks import similarity as bench


def analyse(*texts, discovery=DiscoveryConfig()):
    run = prepare_run(texts, check=True)
    stats = calculate_run_statistics(run, discovery=discovery, check=True)
    report = calculate_similarity(stats)
    check_similarity(stats, report, evidence=True)
    return report


class TestSimilarityIntegration(TestCase):
    def test_three_passage_requirement(self):
        r = analyse("Cats chase mice.", "Cats chase birds.", "Dogs chase birds.")
        self.assertEqual(r.pair_count, 3)
        self.assertEqual(r.matrix("wording_jaccard").percentages,
                         ((100, 50, 20), (50, 100, 50), (20, 50, 100)))
        self.assertEqual(r.phrase_matrix(2).values[0], (1, 1/3, 0))

    def test_spelling_and_lemma(self):
        pair = analyse("The dogs chased the cats.", "The dog chased the cat.").pair(0, 1)
        self.assertEqual(pair.phrases.at(2, "normalised").phrase(("the", "dog")).values(), (1, 1))
        self.assertEqual(analyse("We like the colour.", "We like the color.").pair(0, 1)
                         .content.term("color").values(), (1, 1))

    def test_mixed_numeric_and_reference_exclusions(self):
        r = analyse("43", "forty-three", "2 million", "10:30 AM", "https://example.org", "Read books.")
        self.assertEqual(r.pair_count, 15)
        for i in range(5):
            self.assertEqual(r.pair(5, i).wording.cosine.reason, "no_vocabulary_second")
            self.assertEqual(r.pair(i, 5).phrases.at(2).jaccard.reason, "no_ngrams_first")

    def test_original_contraction_spans(self):
        a = "We don’t agree. We don't agree."
        p = analyse(a, "We do not agree.").pair(0, 1)
        row = p.phrases.at(2).phrase(("we", "don't"))
        self.assertEqual(row.values(), (2, 0))
        self.assertEqual([s.extract(a) for s in row.first.spans], ["We don’t", "We don't"])

    def test_list_items_and_numbers(self):
        p = analyse("1. Green tea\n2. Red apples", "Green tea red apples.").pair(0, 1)
        self.assertEqual(p.phrases.at(2).phrase(("tea", "red")).values(), (0, 1))

    def test_full_range_and_duplicates(self):
        a = "The creative team analysed different colours and compared several carefully selected designs today."
        r = analyse(a, "We compared the designs.", a, discovery=DiscoveryConfig(2, 10))
        self.assertIs(r.inputs[0], r.inputs[2])
        self.assertEqual(r.phrase_matrix(10, metric="cosine").cell(0, 2).value, 1)
        self.assertIsNone(r.phrase_matrix(10).cell(1, 1).value)

    def test_reads_do_not_load_model(self):
        run = prepare_run(["We drink green tea.", "I like green tea."], check=True)
        stats = calculate_run_statistics(run, check=True)
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("model requested")):
            r = calculate_similarity(stats)
            check_similarity(stats, r, evidence=True)
            self.assertTrue(r.pair(1, 0).phrases.at(2).frequencies(FrequencyQuery(group="shared")))

    def test_reordered_benchmark(self):
        pair = analyse(*bench.scenarios()["reordered"]).pair(0, 1)
        self.assertEqual(pair.wording.cosine.value, 1)
        self.assertEqual([v.shared_count for v in pair.phrases.wording], [7, 4, 1, 0])

    def test_empty_phrase_benchmark(self):
        p = analyse(*bench.scenarios()["empty-phrases"]).pair(0, 1)
        self.assertEqual(p.wording.cosine.value, 1)
        self.assertEqual(p.phrases.at(2).cosine.reason, "no_ngrams_both")

    def test_warm_benchmark(self):
        t = bench.measure(bench.scenarios()["short"], 1, detailed=True)
        self.assertEqual(t.pairs, 1)
        self.assertAlmostEqual(t.values["Total"], sum(t.values[k] for k in bench.TIMES[:3]))
        self.assertTrue(all(value >= 0 for value in t.values.values()))
