"""Cross-stage invariants and independent reference calculations for Phase 6D."""

from collections import Counter
from itertools import combinations
from math import hypot
from random import Random
from string import ascii_lowercase
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.ngrams import DiscoveryConfig, View
from analysis.run import ProcessedRun
from analysis.similarity import calculate_similarity
from analysis.similarity_consistency import check_similarity
from analysis.similarity_matrix import METRICS, PHRASE_METRICS

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def statistics(*texts, config=DiscoveryConfig()):
    inputs = tuple(prepared(text) if isinstance(text, str) else text for text in texts)
    return calculate_run_statistics(ProcessedRun(inputs, (), (), None), discovery=config)


def compare(*texts):
    stats = statistics(*texts)
    report = calculate_similarity(stats)
    check_similarity(stats, report, evidence=True)
    return report.pair(0, 1)


class TestSimilarityRegression(TestCase):
    def reference(self, result, left, right):
        a, b = Counter(left), Counter(right)
        union = sorted(a.keys() | b.keys())
        common = len(a.keys() & b.keys())
        self.assertEqual((result.shared_count, result.union_count), (common, len(union)))
        self.assertEqual(result.first_only_count + common + result.second_only_count, len(union))
        scores = (result.jaccard, result.first_coverage, result.second_coverage, result.cosine)
        if not a or not b:
            self.assertTrue(all(not score.available for score in scores))
            return
        x, y = ([c[k] for k in union] for c in (a, b))
        dot = sum(i * j for i, j in zip(x, y, strict=True))
        expected = (common / len(union), common / len(a), common / len(b), dot / (hypot(*x) * hypot(*y)))
        for score, target in zip(scores, expected, strict=True):
            self.assertAlmostEqual(score.value, target, places=14)
        self.assertEqual(result.dot_product, dot)
        self.assertLessEqual(result.jaccard.value, min(result.first_coverage.value, result.second_coverage.value))

    def test_generated_runs(self):
        rng = Random(640)
        pool = "green yellow purple cat bird desk tree".split()
        for count in range(2, 7):
            words = [rng.choices(pool, k=rng.randrange(2, 18)) for _ in range(count)]
            s = statistics(*(" ".join(row) for row in words), config=DiscoveryConfig(2, 10))
            r = calculate_similarity(s)
            check_similarity(s, r, evidence=True)
            for i, j in combinations(range(count), 2):
                pair = r.pair(i, j)
                self.reference(pair.wording, words[i], words[j])
                self.reference(pair.content, words[i], words[j])
                for n in range(2, 11):
                    a, b = ([tuple(row[k:k+n]) for k in range(len(row) - n + 1)]
                            for row in (words[i], words[j]))
                    self.reference(pair.phrases.at(n), a, b)
                    self.reference(pair.phrases.at(n, "normalised"), a, b)

    def test_all_counts_and_matrices(self):
        pool = ("colour chart", "color chart", "the and of", "red", "red red red", "green tea")
        views: tuple[View, ...] = ("wording", "normalised")
        for size in range(2, 7):
            stats = statistics(*pool[:size])
            r = calculate_similarity(stats, check=True)
            self.assertEqual(r.pair_count, size * (size - 1) // 2)
            for i, j in combinations(range(size), 2):
                self.assertEqual(r.pair(j, i).reversed(), r.pair(i, j))
            matrices = [r.matrix(m) for m in METRICS]
            phrases = [r.phrase_matrix(n, v, m) for n in range(2, 6) for v in views for m in PHRASE_METRICS]
            self.assertEqual(len(matrices) + len(phrases), 30)
            for matrix in (*matrices, *phrases):
                for i, j in combinations(range(size), 2):
                    if not matrix.metric.endswith("coverage"):
                        self.assertEqual(matrix.cell(i, j), matrix.cell(j, i).reversed())

    def test_permute_add_remove(self):
        inputs = tuple(prepared(t) for t in ("green tea", "the green tea", "red blue", "another example"))
        base = calculate_similarity(statistics(*inputs), check=True)
        for order in ((1, 0), (2, 0, 1), (3, 2, 0, 1)):
            other = calculate_similarity(statistics(*(inputs[i] for i in order)), check=True)
            for i, j in combinations(range(len(order)), 2):
                a = base.pair(order[i], order[j])
                b = other.pair(i, j)
                self.assertEqual((a.wording, a.content, a.phrases), (b.wording, b.content, b.phrases))

    def test_requirements_example(self):
        pair = compare("Cats chase mice.", "Cats chase birds.")
        self.assertEqual(pair.wording.jaccard.value, 0.5)
        self.assertAlmostEqual(pair.wording.cosine.value, 2 / 3)
        self.assertEqual(pair.phrases.at(2).jaccard.value, 1 / 3)
        self.assertEqual(pair.phrases.at(3).cosine.value, 0)
        self.assertIsNone(pair.phrases.at(4).cosine.value)

    def test_identical_inputs(self):
        a = prepared("We like green tea and black coffee.")
        p = compare(a, a)
        for v in (p.wording, p.content, *p.phrases.wording, *p.phrases.normalised):
            self.assertEqual((v.jaccard.value, v.cosine.value), (1, 1))

    def test_no_overlap(self):
        p = compare("green tea", "black coffee")
        for v in (p.wording, p.content, p.phrases.at(2)):
            self.assertEqual((v.jaccard.value, v.cosine.value), (0, 0))
            self.assertEqual(v.shared_count, 0)

    def test_no_general_ordering_of_cosine_and_jaccard(self):
        skewed = compare("red red red blue", "red blue blue blue").wording
        nested = compare("red", "red blue").wording
        self.assertLess(skewed.cosine.value, skewed.jaccard.value)
        self.assertGreater(nested.cosine.value, nested.jaccard.value)

    def test_reordered_words(self):
        p = compare("cats chase dogs", "dogs chase cats")
        self.assertEqual((p.wording.jaccard.value, p.wording.cosine.value), (1, 1))
        self.assertEqual(p.phrases.at(2).cosine.value, 0)

    def test_proportional_repetition(self):
        a = "Red red green blue yellow."
        p = compare(prepared(a), prepared(a, a, a))
        for v in (p.wording, p.content, *p.phrases.wording):
            self.assertEqual(v.cosine.value, 1)
            self.assertAlmostEqual(v.second_magnitude, v.first_magnitude * 3)
            self.assertEqual(v.second.squared_magnitude, 9 * v.first.squared_magnitude)

    def test_coverage_and_extension(self):
        p = compare("green tea", "green tea is very popular")
        for v in (p.wording, p.phrases.at(2)):
            self.assertEqual(v.first_coverage.value, 1)
            self.assertLess(v.second_coverage.value, 1)
            self.assertEqual(v.jaccard.value, v.second_coverage.value)

    def test_empty_views(self):
        p = compare("the and of", "of the and")
        self.assertEqual(p.wording.jaccard.value, 1)
        self.assertEqual(p.content.cosine.reason, "no_vocabulary_both")
        self.assertTrue(p.phrases.at(2).cosine.available)
        self.assertEqual(p.phrases.at(4).jaccard.reason, "no_ngrams_both")

    def test_only_numbers(self):
        p = compare(prepared("43", numbers=("43",)), prepared("52", numbers=("52",)))
        self.assertIsNone(p.wording.jaccard.value)
        self.assertIsNone(p.content.cosine.value)
        self.assertIsNone(p.phrases.at(2).cosine.value)

    def test_spelling_normalisation(self):
        p = compare("colour chart", "color chart")
        self.assertEqual(p.wording.jaccard.value, 1 / 3)
        self.assertEqual(p.content.cosine.value, 1)
        self.assertEqual(p.phrases.at(2).jaccard.value, 0)
        self.assertEqual(p.phrases.at(2, "normalised").jaccard.value, 1)

    def test_contraction_boundaries(self):
        p = compare("We don't agree.", "We do not agree.")
        self.assertEqual(p.content.cosine.value, 1)
        self.assertEqual(p.phrases.at(2, "normalised").shared_count, 0)

    def test_punctuation(self):
        p = compare("green, tea", "green tea")
        self.assertEqual(p.wording.cosine.value, 1)
        self.assertEqual(p.phrases.at(2).cosine.reason, "no_ngrams_first")

    def test_reference_boundaries(self):
        p = compare("red https://example.org blue", "red blue")
        self.assertEqual(p.wording.jaccard.value, 1)
        self.assertEqual(p.phrases.at(2).jaccard.reason, "no_ngrams_first")

    def test_filter_pages(self):
        terms = ["word" + c + d for c in "abc" for d in ascii_lowercase]
        p = compare(" ".join(terms), " ".join(terms[:53]))
        for v in (p.wording, p.phrases.at(2)):
            before = (v.jaccard, v.cosine, v.first_coverage, v.second_coverage)
            for group in ("all", "first_only", "shared"):
                rows = v.frequencies(FrequencyQuery(group=group, limit=1000))
                pages = tuple(row for i in range(0, v.union_count, 25)
                              for row in v.frequencies(FrequencyQuery(group=group, offset=i)))
                self.assertEqual(rows, pages)
            self.assertEqual(before, (v.jaccard, v.cosine, v.first_coverage, v.second_coverage))

    def test_reverse_frequency_evidence(self):
        p = compare("red green green tea", "green tea red green tea")
        for v in (p.wording, p.content, p.phrases.at(2)):
            forward, backward = v.frequencies(), v.reversed().frequencies()
            for x, y in zip(forward, backward, strict=True):
                self.assertEqual(x.first, y.second)
                self.assertEqual(x.second, y.first)
                self.assertEqual(x.values(), y.values()[::-1])
                self.assertEqual(x.contribution, y.contribution)
                for unit in ("raw", 10, 25):
                    delta = y.difference(unit)
                    assert delta is not None
                    self.assertEqual(x.difference(unit), -delta)

    def test_no_earlier_stages(self):
        stats = statistics("Green tea.", "Green tea and coffee.")
        with patch("analysis.run._prepare", side_effect=AssertionError("reparsed")), \
                patch("analysis.descriptive.calculate_passage_statistics", side_effect=AssertionError("stats")), \
                patch("analysis.descriptive.discover_passage", side_effect=AssertionError("discovery")), \
                patch("analysis.descriptive.compare_discoveries", side_effect=AssertionError("comparison")), \
                patch("analysis.ngrams.normalise_word", side_effect=AssertionError("normalised")):
            report = calculate_similarity(stats)
            check_similarity(stats, report, evidence=True)

    def test_no_rescoring_on_reads(self):
        s = calculate_similarity(statistics("red blue", "red green"))
        with patch("analysis.similarity.compare_vocabulary", side_effect=AssertionError("rescored")), \
                patch("analysis.phrase_similarity._compare", side_effect=AssertionError("rescored")):
            for m in METRICS:
                s.matrix(m)
            for metric in PHRASE_METRICS:
                s.phrase_matrix(2, metric=metric)
            pair = s.pair(1, 0)
            pair.content.frequencies()
            pair.phrases.at(2).frequencies()

    def test_duplicate_position_invariance(self):
        a, b = prepared("red green"), prepared("red blue green")
        s = calculate_similarity(statistics(a, b, a, b, a, b), check=True)
        self.assertEqual(s.pair_count, 15)
        self.assertEqual(s.pair(0, 1).phrases, s.pair(4, 5).phrases)
        self.assertEqual(s.matrix("wording_cosine").scores[0], s.matrix("wording_cosine").scores[4])

    def test_custom_lengths_do_not_change_vocabulary(self):
        a, b = "Green tea is popular.", "Green tea is nice."
        x = calculate_similarity(statistics(a, b)).pair(0, 1)
        y = calculate_similarity(statistics(a, b, config=DiscoveryConfig(6, 10))).pair(0, 1)
        self.assertEqual((x.wording, x.content), (y.wording, y.content))
        self.assertTrue(all(not v.cosine.available for v in y.phrases.wording))
