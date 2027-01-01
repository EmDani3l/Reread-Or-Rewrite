"""Integration with prepared English passages, original text and numerical exclusions."""

from collections import Counter
from math import fsum, hypot
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.run import prepare_run
from analysis.similarity import calculate_similarity


def report(*texts):
    run = prepare_run(texts, check=True)
    stats = calculate_run_statistics(run, check=True)
    return calculate_similarity(stats, check=True)


class TestCosinePipeline(TestCase):
    def test_three_passages(self):
        s = report("Cats chase mice.", "Cats chase birds.", "Dogs chase birds.")
        m = s.matrix("wording_cosine")
        self.assertAlmostEqual(m.values[0][1], 2 / 3)
        self.assertAlmostEqual(m.values[0][2], 1 / 3)
        self.assertAlmostEqual(m.values[1][2], 2 / 3)

    def test_repeated_words(self):
        v = report("Apple apple apple apple banana.", "Apple banana banana banana banana.").pair(0, 1)
        self.assertEqual(v.wording.jaccard.value, 1)
        self.assertAlmostEqual(v.wording.cosine.value, 8 / 17)

    def test_spelling(self):
        v = report("We like the colour.", "We like the color.").pair(0, 1)
        self.assertAlmostEqual(v.wording.cosine.value, 0.75)
        row = v.content.term("color")
        self.assertEqual(row.product, 1)
        self.assertEqual(row.first.spans[0].extract("We like the colour."), "colour")

    def test_contraction(self):
        a = "We don't agree."
        v = report(a, "We do not agree.").pair(0, 1)
        row = v.content.term("not")
        self.assertEqual(row.product, 1)
        self.assertEqual(row.first.spans[0].extract(a), "don't")
        self.assertAlmostEqual(row.difference(10), 10 / 4 - 10 / 3)

    def test_lemma(self):
        a = "The dogs played with other dogs."
        v = report(a, "A dog sleeps.").pair(0, 1).content
        row = v.term("dog")
        self.assertEqual(row.product, 2)
        self.assertEqual([s.extract(a) for s in row.first.spans], ["dogs", "dogs"])

    def test_numbers(self):
        s = report("43", "forty-three", "2 million", "10:30 AM")
        for pair in s.pairs:
            for view in (pair.wording, pair.content):
                self.assertEqual(view.cosine.reason, "no_vocabulary_both")
                self.assertEqual(view.frequencies(), ())

    def test_references_and_numbers(self):
        v = report("Read 43 reports at https://example.org.",
                   "Read 52 reports at help@example.org.").pair(0, 1).wording
        self.assertEqual((v.dot_product, v.cosine.value), (3, 1))
        self.assertEqual(v.term("reports").values(25), (5, 5))

    def test_unavailable(self):
        s = report("https://example.org", "We read books.")
        self.assertEqual(s.matrix("wording_cosine").cell(0, 1).reason, "no_vocabulary_first")
        self.assertEqual(s.pair(1, 0).content.cosine.reason, "no_vocabulary_second")

    def test_reuse(self):
        a = "Green tea and black coffee."
        stats = calculate_run_statistics(prepare_run([a, "Green tea.", a], check=True), check=True)
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            s = calculate_similarity(stats, check=True)
            self.assertIs(s.inputs[0], s.inputs[2])
            self.assertEqual(s.pair(0, 2).wording.cosine.value, 1)
            self.assertTrue(s.pair(1, 0).content.frequencies(FrequencyQuery(group="shared")))

    def test_six_inputs_against_prepared_terms(self):
        run = prepare_run(["The well-known artist paints a café.", "The artist paints a cafe.",
                           "Cats chase mice.", "Cats chase birds.", "The dogs played with other dogs.",
                           "A dog sleeps."], check=True)
        s = calculate_similarity(calculate_run_statistics(run, check=True), check=True)
        self.assertEqual(s.pair_count, 15)
        for pair in s.pairs:
            a, b = run.passages[pair.positions.first], run.passages[pair.positions.second]
            for view, x, y in ((pair.wording, a.wording_terms, b.wording_terms),
                               (pair.content, a.content_terms, b.content_terms)):
                left, right = Counter(x), Counter(y)
                keys = sorted(set(left) | set(right))
                u, v = ([counts[k] for k in keys] for counts in (left, right))
                expected = sum(i * j for i, j in zip(u, v, strict=True)) / (hypot(*u) * hypot(*v))
                self.assertAlmostEqual(view.cosine.value, expected)
                rows = view.frequencies(FrequencyQuery(limit=len(keys)))
                contributions = tuple(row.contribution for row in rows)
                self.assertNotIn(None, contributions)
                self.assertAlmostEqual(fsum(c for c in contributions if c is not None), expected)
