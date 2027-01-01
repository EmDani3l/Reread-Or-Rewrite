"""Hand-counted examples and an independent dense reference for phrase comparisons."""

from collections import Counter
from math import fsum, hypot, sqrt
from random import Random
from unittest import TestCase

from analysis.descriptive import calculate_run_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.ngrams import DiscoveryConfig
from analysis.run import ProcessedRun
from analysis.similarity import calculate_similarity

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def compare(*items, config=DiscoveryConfig()):
    passages = tuple(prepared(item) if isinstance(item, str) else item for item in items)
    stats = calculate_run_statistics(ProcessedRun(passages, (), (), None), discovery=config)
    return calculate_similarity(stats, check=True).pair(0, 1).phrases


class TestPhraseSimilarity(TestCase):
    def test_requirements(self):
        p = compare("Cats chase mice.", "Cats chase birds.")
        b = p.at(2)
        self.assertEqual((b.shared_count, b.union_count), (1, 3))
        self.assertEqual((b.first_count, b.second_count), (2, 2))
        self.assertEqual((b.first_only_count, b.second_only_count), (1, 1))
        self.assertEqual(b.jaccard.value, 1 / 3)
        self.assertAlmostEqual(b.cosine.value, 0.5)
        self.assertEqual(p.at(3).jaccard.value, 0)
        self.assertEqual(p.at(4).jaccard.reason, "no_ngrams_both")

    def test_reordered_fox(self):
        p = compare("The quick brown fox jumps over the lazy dog.",
                    "The lazy dog jumps over the quick brown fox.")
        for n, shared, union in ((2, 7, 9), (3, 4, 10), (4, 1, 11), (5, 0, 10)):
            v = p.at(n)
            self.assertEqual((v.shared_count, v.union_count), (shared, union))
            self.assertEqual(v.jaccard.value, shared / union)
            self.assertAlmostEqual(v.cosine.value, shared / (10 - n))

    def test_expansion(self):
        v = compare("Cats chase mice.", "Cats chase mice while dogs play outside.").at(2)
        self.assertEqual((v.first_coverage.value, v.second_coverage.value), (1, 1 / 3))
        self.assertEqual(v.jaccard.value, 1 / 3)
        self.assertAlmostEqual(v.cosine.value, 1 / sqrt(3))

    def test_same_distinct_set_different_frequencies(self):
        a = prepared(*(["For example."] * 4 + ["In conclusion."]))
        b = prepared(*(["In conclusion."] * 4 + ["For example."]))
        v = compare(a, b).at(2)
        self.assertEqual((v.first.total, v.second.total), (5, 5))
        self.assertEqual(v.jaccard.value, 1)
        self.assertEqual(v.dot_product, 8)
        self.assertEqual((v.first_magnitude, v.second_magnitude), (sqrt(17), sqrt(17)))
        self.assertAlmostEqual(v.cosine.value, 8 / 17)

    def test_overlapping_starts(self):
        p = compare("go go go go", "go go go")
        self.assertEqual(p.at(2).phrase(("go", "go")).values(), (3, 2))
        self.assertEqual(p.at(2).dot_product, 6)
        self.assertEqual(p.at(3).first.total, 2)
        self.assertEqual(p.at(3).cosine.value, 1)
        self.assertEqual(p.at(4).cosine.reason, "no_ngrams_second")

    def test_disjoint(self):
        v = compare("green tea", "black coffee").at(2)
        for score in (v.jaccard, v.cosine, v.first_coverage, v.second_coverage):
            self.assertEqual(score.percentage, 0)
            self.assertIsNone(score.reason)

    def test_empty_reasons(self):
        for a, b, side in (("red", "red blue", "first"), ("red blue", "red", "second"),
                           ("red", "blue", "both")):
            v = compare(a, b).at(2)
            for score in (v.jaccard, v.cosine, v.first_coverage, v.second_coverage):
                self.assertEqual(score.reason, "no_ngrams_" + side)
                self.assertFalse(score.available)
                self.assertIsNone(score.value)
                self.assertEqual(score.reversed().reversed(), score)

    def test_one_eligible_window(self):
        v = compare("red blue", "RED BLUE").at(2)
        self.assertEqual((v.jaccard.value, v.cosine.value), (1, 1))
        self.assertEqual((v.first.total, v.second.total), (1, 1))

    def test_spelling_equivalence(self):
        p = compare("favourite colour", "favorite color")
        self.assertEqual(p.at(2).jaccard.value, 0)
        self.assertEqual(p.at(2, "normalised").cosine.value, 1)

    def test_accents(self):
        self.assertEqual(compare("café culture", "cafe culture").at(2, "normalised").jaccard.value, 0)

    def test_stop_words_preserved(self):
        p = compare("sat on the mat", "sat mat")
        for v in (p.at(2), p.at(2, "normalised")):
            self.assertEqual(v.shared_count, 0)
            self.assertEqual(v.phrase(("on", "the")).values(), (1, 0))
            self.assertEqual(v.phrase(("sat", "mat")).values(), (0, 1))

    def test_compounds_and_contractions(self):
        for a, b in (("don't agree", "do not agree"), ("well-known artist", "well known artist")):
            v = compare(a, b).at(2, "normalised")
            self.assertEqual(v.first.total, 1)
            self.assertEqual(v.shared_count, 0)

    def test_boundaries(self):
        for a in (prepared("green, tea"), prepared("green; tea"), prepared("green.", "Tea."),
                  prepared("green\n\n", "tea"), prepared("green 43 tea", numbers=("43",)),
                  prepared("green https://example.org tea"), prepared("green help@example.org tea")):
            with self.subTest(text=a.original_text):
                p = compare(a, "green tea")
                for v in (p.at(2), p.at(2, "normalised")):
                    self.assertEqual(v.first.total, 0)
                    self.assertEqual(v.cosine.reason, "no_ngrams_first")

    def test_whitespace(self):
        self.assertEqual(compare("green    tea", "Green\ttea").at(2).cosine.value, 1)

    def test_full_range(self):
        text = "red blue green white black yellow orange purple pink brown"
        p = compare(text, text, config=DiscoveryConfig(2, 10))
        for n in range(2, 11):
            v = p.at(n)
            self.assertEqual((v.n, v.first.total, v.first_count), (n, 11 - n, 11 - n))
            self.assertEqual((v.cosine.value, v.jaccard.value), (1, 1))

    def test_single_length(self):
        p = compare("red blue green", "red blue green", config=DiscoveryConfig(3, 3))
        self.assertEqual(len(p.wording), 1)
        self.assertEqual(p.at(3).n, 3)
        with self.assertRaises(ValueError):
            p.at(2)

    def test_independent_generated_sequences(self):
        rng = Random(630)
        for _ in range(32):
            a, b = (rng.choices(["red", "blue", "green"], k=rng.randrange(10, 25)) for _ in range(2))
            p = compare(" ".join(a), " ".join(b), config=DiscoveryConfig(2, 10))
            for n in range(2, 11):
                x, y = (Counter(tuple(words[i:i+n]) for i in range(len(words) - n + 1))
                        for words in (a, b))
                keys = sorted(x.keys() | y.keys())
                u, w = ([counts[k] for k in keys] for counts in (x, y))
                dot = sum(i * j for i, j in zip(u, w, strict=True))
                common = len(x & y)
                v = p.at(n)
                self.assertEqual(v.dot_product, dot)
                self.assertEqual(v.jaccard.value, common / len(keys))
                self.assertAlmostEqual(v.cosine.value, dot / (hypot(*u) * hypot(*w)), places=14)
                self.assertEqual(v.first_coverage.value, common / len(x))
                self.assertEqual(v.second_coverage.value, common / len(y))
                rows = v.frequencies(FrequencyQuery(sort="alphabetical", limit=len(keys)))
                self.assertEqual([r.key for r in rows], keys)
                self.assertEqual([r.values() for r in rows], list(zip(u, w, strict=True)))
                fractions = [r.contribution for r in rows]
                points = [r.contribution_points for r in rows]
                self.assertNotIn(None, fractions)
                self.assertNotIn(None, points)
                self.assertAlmostEqual(fsum(c for c in fractions if c is not None), v.cosine.value)
                self.assertAlmostEqual(fsum(c for c in points if c is not None), v.cosine.percentage)
                if dot:
                    shares = [r.contribution_share for r in rows]
                    self.assertNotIn(None, shares)
                    self.assertAlmostEqual(fsum(c for c in shares if c is not None), 100)
