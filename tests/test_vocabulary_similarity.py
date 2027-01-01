"""Independently counted vocabulary examples and deterministic generated cases."""

from collections import Counter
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


def compare(left, right):
    return compare_vocabulary(inputs(left).wording, inputs(right).wording)


class TestVocabularySimilarity(TestCase):
    def test_cat_and_dog(self):
        v = compare("The cat sat on the mat.", "The dog sat on the rug.")
        self.assertEqual((v.first_count, v.second_count, v.shared_count, v.union_count), (5, 5, 3, 7))
        self.assertEqual((v.first_only_count, v.second_only_count), (2, 2))
        self.assertEqual(v.jaccard.value, 3 / 7)

    def test_requirements_example(self):
        v = compare("Cats chase mice.", "Cats chase birds.")
        self.assertEqual(v.jaccard.percentage, 50)

    def test_identity(self):
        self.assertEqual(compare("cat dog", "cat dog").jaccard.value, 1)

    def test_distinct_word_order(self):
        self.assertEqual(compare("a b c", "c b a").jaccard.value, 1)

    def test_disjoint(self):
        v = compare("a b c", "d e f")
        for s in (v.jaccard, v.first_coverage, v.second_coverage):
            self.assertEqual(s.value, 0)
            self.assertIsNone(s.reason)

    def test_repetition_is_unweighted(self):
        a = compare("apple apple apple apple banana", "apple banana banana banana banana")
        self.assertEqual(a.jaccard.value, 1)
        self.assertEqual(a.term("apple").values(), (4, 1))

    def test_coverage(self):
        v = compare("Cats chase mice.", "Cats chase mice while dogs play outside.")
        self.assertEqual(v.jaccard.value, 3 / 7)
        self.assertEqual(v.first_coverage.value, 1)
        self.assertEqual(v.second_coverage.value, 3 / 7)

    def test_reverse_coverage(self):
        v = compare("a b", "a b c d")
        self.assertEqual(v.reversed().first_coverage.value, 0.5)
        self.assertEqual(v.reversed().second_coverage.value, 1)
        self.assertEqual(v.reversed().first_only_count, 2)
        self.assertEqual(v.reversed().reversed(), v)

    def test_single_term(self):
        self.assertEqual(compare("a", "b").jaccard.value, 0)
        self.assertEqual(compare("a", "a a").jaccard.value, 1)
        self.assertEqual(compare("a", "a b c").jaccard.value, 1 / 3)

    def test_empty_inputs(self):
        for left, right, side in (("", "", "both"), ("", "red", "first"), ("red", "", "second")):
            v = compare(left, right)
            for score in (v.jaccard, v.first_coverage, v.second_coverage):
                self.assertIsNone(score.value)
                self.assertEqual(score.reason, "no_vocabulary_" + side)

    def test_stop_words(self):
        a = inputs("the and of")
        self.assertEqual(compare_vocabulary(a.wording, a.wording).jaccard.value, 1)
        self.assertIsNone(compare_vocabulary(a.content, a.content).jaccard.value)

    def test_spelling(self):
        a, b = inputs("colour chart"), inputs("color chart")
        self.assertEqual(compare_vocabulary(a.wording, b.wording).jaccard.value, 1 / 3)
        self.assertEqual(compare_vocabulary(a.content, b.content).jaccard.value, 1)

    def test_accents(self):
        a, b = inputs("café"), inputs("cafe")
        self.assertEqual(compare_vocabulary(a.content, b.content).jaccard.value, 0)

    def test_compounds(self):
        a, b = inputs("blue-green"), inputs("blue green")
        self.assertEqual(compare_vocabulary(a.wording, b.wording).jaccard.value, 0)
        self.assertEqual(compare_vocabulary(a.content, b.content).jaccard.value, 1)

    def test_contractions(self):
        a, b = inputs("We don’t agree."), inputs("We do not agree.")
        self.assertEqual(compare_vocabulary(a.wording, b.wording).jaccard.value, 2 / 5)
        self.assertEqual(compare_vocabulary(a.content, b.content).jaccard.value, 1)

    def test_generated_multisets(self):
        rng = Random(610)
        pool = "green red blue yellow cat bird dog tree car desk".split()
        for _ in range(60):
            left, right = (rng.choices(pool, k=rng.randint(1, 25)) for _ in range(2))
            # Count the distinct keys of multiset intersection and union independently.
            x, y = Counter(left), Counter(right)
            shared = len(x & y)
            a, b = inputs(" ".join(left)).wording, inputs(" ".join(right)).wording
            v = compare_vocabulary(a, b)
            self.assertEqual(v.jaccard.value, shared / len(x | y))
            self.assertEqual(v.first_coverage.value, shared / len(x))
            self.assertEqual(v.second_coverage.value, shared / len(y))
            self.assertEqual(compare_vocabulary(b, a), v.reversed())
            self.assertLessEqual(v.jaccard.value or 0, v.first_coverage.value or 0)
            self.assertLessEqual(v.jaccard.value or 0, v.second_coverage.value or 0)
