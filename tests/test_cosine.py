"""Check sparse results against hand calculations and independent dense vectors."""

from collections import Counter
from math import fsum, hypot, sqrt
from random import Random
from unittest import TestCase

from analysis.descriptive import calculate_passage_statistics
from analysis.similarity_evidence import ComparisonInputs
from analysis.vocabulary_similarity import compare_vocabulary

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def inputs(text):
    return ComparisonInputs.build(calculate_passage_statistics(prepared(text)))


def wording(a, b):
    return compare_vocabulary(inputs(a).wording, inputs(b).wording)


class TestCosine(TestCase):
    def test_same_set_different_weights(self):
        v = wording("apple apple apple apple banana", "apple banana banana banana banana")
        self.assertEqual(v.jaccard.value, 1)
        self.assertEqual(v.dot_product, 8)
        self.assertEqual(v.first.squared_magnitude, 17)
        self.assertEqual(v.first_magnitude, sqrt(17))
        self.assertEqual(v.second_magnitude, sqrt(17))
        self.assertAlmostEqual(v.cosine.value, 8 / 17, places=14)
        self.assertAlmostEqual(v.cosine.percentage, 800 / 17)

    def test_includes_exclusive_terms_in_norm(self):
        v = wording("cat", "cat dog")
        self.assertAlmostEqual(v.cosine.value, 1 / sqrt(2))
        self.assertEqual(v.term("dog").contribution, 0)
        self.assertEqual(v.term("dog").contribution_share, 0)

    def test_proportional_counts(self):
        v = wording("cat cat dog", "dog cat cat cat dog cat")
        self.assertEqual(v.dot_product, 10)
        self.assertEqual(v.cosine.value, 1.0)
        self.assertEqual(v.term("cat").difference(), 0)

    def test_permutation(self):
        self.assertEqual(wording("red blue green", "blue green red").cosine.value, 1)

    def test_singleton(self):
        self.assertEqual(wording("red", "red red red").cosine.percentage, 100)

    def test_disjoint(self):
        v = wording("cat cat", "bird dog")
        self.assertTrue(v.cosine.available)
        self.assertEqual((v.dot_product, v.cosine.value), (0, 0))
        for row in v.frequencies():
            self.assertEqual((row.contribution, row.contribution_points), (0, 0))
            self.assertIsNone(row.contribution_share)

    def test_empty(self):
        for a, b, side in (("", "", "both"), ("", "red", "first"), ("red", "", "second")):
            v = wording(a, b)
            self.assertEqual(v.dot_product, 0)
            self.assertEqual(v.cosine.reason, "no_vocabulary_" + side)
            self.assertIsNone(v.cosine.percentage)
            for row in v.frequencies():
                self.assertEqual((row.contribution, row.contribution_points,
                                  row.contribution_share), (None, None, None))

    def test_stopwords_only(self):
        a, b = inputs("the and of"), inputs("the dog")
        self.assertEqual(compare_vocabulary(a.content, b.content).cosine.reason, "no_vocabulary_first")
        self.assertAlmostEqual(compare_vocabulary(a.wording, b.wording).cosine.value, 1 / sqrt(6))

    def test_frequent_grammatical_words(self):
        a = inputs("the " * 10 + "cat cat cat dog food food")
        b = inputs("the " * 10 + "dog dog dog cat food food")
        v = compare_vocabulary(a.wording, b.wording)
        row = v.term("the")
        self.assertEqual(row.product, 100)
        self.assertEqual(v.dot_product, 110)
        self.assertAlmostEqual(row.contribution, 100 / 114)
        self.assertAlmostEqual(row.contribution_points, 10000 / 114)
        self.assertAlmostEqual(row.contribution_share, 10000 / 110)
        self.assertAlmostEqual(compare_vocabulary(a.content, b.content).cosine.value, 10 / 14)

    def test_wording_and_content(self):
        for x, y, expected in (("colour chart", "color chart", 0.5),
                               ("blue-green", "blue green", 0),
                               ("We don't agree.", "We do not agree.", 2 / sqrt(12))):
            a, b = inputs(x), inputs(y)
            self.assertAlmostEqual(compare_vocabulary(a.wording, b.wording).cosine.value, expected)
            self.assertEqual(compare_vocabulary(a.content, b.content).cosine.value, 1)

    def test_accents(self):
        a, b = inputs("café"), inputs("cafe")
        self.assertEqual(compare_vocabulary(a.content, b.content).cosine.value, 0)

    def test_separate_magnitudes(self):
        a = inputs("the the dog")
        self.assertEqual((a.wording.squared_magnitude, a.content.squared_magnitude), (5, 1))

    def test_generated_counts(self):
        rng = Random(620)
        terms = "red blue green yellow bird cat dog tree car desk pen".split()
        for _ in range(60):
            a, b = (rng.choices(terms, k=rng.randint(1, 35)) for _ in range(2))
            left, right = Counter(a), Counter(b)
            x, y = ([c[t] for t in terms] for c in (left, right))
            dot = sum(i * j for i, j in zip(x, y, strict=True))
            expected = dot / (hypot(*x) * hypot(*y))
            v = wording(" ".join(a), " ".join(b))
            self.assertEqual(v.dot_product, dot)
            self.assertAlmostEqual(v.cosine.value, expected, places=14)
            self.assertEqual(compare_vocabulary(v.second, v.first), v.reversed())
            rows = v.frequencies()
            self.assertEqual(len(rows), len(left | right))
            self.assertEqual(sum(r.product for r in rows), dot)
            self.assertAlmostEqual(fsum(r.contribution for r in rows), expected)
            self.assertAlmostEqual(fsum(r.contribution_points for r in rows), 100 * expected)
            if dot:
                self.assertAlmostEqual(fsum(r.contribution_share for r in rows), 100)
            for row in rows:
                self.assertEqual(row.values(), (left[row.term], right[row.term]))
                self.assertAlmostEqual(row.difference(), 25 * (right[row.term] / len(b)
                                                               - left[row.term] / len(a)))
