"""Phase 6A checks with the installed English model and numerical recognisers."""

from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.run import prepare_run
from analysis.similarity import calculate_similarity


def compare(*texts):
    run = prepare_run(texts, check=True)
    stats = calculate_run_statistics(run, check=True)
    return calculate_similarity(stats, check=True)


class TestSimilarityPipeline(TestCase):
    def test_three_passages(self):
        s = compare("Cats chase mice.", "Cats chase birds.", "Dogs chase birds.")
        self.assertEqual(s.pair_count, 3)
        outer = s.pair(0, 2).wording
        self.assertEqual((outer.shared_count, outer.union_count), (1, 5))
        self.assertEqual([row.term for row in outer.evidence()], ["chase"])
        self.assertEqual(s.matrix("wording_jaccard").percentages,
                         ((100, 50, 20), (50, 100, 50), (20, 50, 100)))

    def test_spelling(self):
        v = compare("We like the colour.", "We like the color.").pair(0, 1)
        self.assertEqual(v.wording.jaccard.value, 3 / 5)
        self.assertEqual(v.content.term("color").values(), (1, 1))

    def test_contraction(self):
        a = "We don't agree."
        v = compare(a, "We do not agree.").pair(0, 1)
        self.assertEqual(v.wording.jaccard.value, 2 / 5)
        self.assertEqual(v.content.term("not").first.spans[0].extract(a), "don't")
        self.assertEqual(v.content.term("not").values(), (1, 1))

    def test_lemmas_and_originals(self):
        # Keep both plural nouns in clear noun phrases, away from sentence starts.
        plural = "The dogs played with other dogs."
        mixed_case = "Dogs chase dogs."
        report = compare(plural, "A dog sleeps.", mixed_case)
        lemma = report.pair(0, 1).content.term("dog")
        self.assertEqual(lemma.values(), (2, 1))
        self.assertEqual([s.extract(plural) for s in lemma.first.spans], ["dogs", "dogs"])

        # Wording preserves both source spellings regardless of the model's POS tags.
        forms = report.pair(2, 1).wording.term("dogs")
        self.assertEqual(forms.values(), (2, 0))
        self.assertEqual([s.extract(mixed_case) for s in forms.first.spans], ["Dogs", "dogs"])

    def test_numbers_only(self):
        s = compare("43", "forty-three", "2 million", "10:30 AM")
        self.assertEqual(s.pair_count, 6)
        for pair in s.pairs:
            self.assertEqual(pair.wording.jaccard.reason, "no_vocabulary_both")
            self.assertIsNone(pair.content.jaccard.value)

    def test_reference_and_number_exclusions(self):
        v = compare("Read 43 reports at https://example.org.",
                    "Read 52 reports at help@example.org.").pair(0, 1).wording
        self.assertEqual((v.shared_count, v.union_count), (3, 3))
        self.assertEqual(v.term("reports").first.word_indices, (2,))
        self.assertEqual(v.term("reports").values(10), (2, 2))

    def test_no_vocabulary(self):
        s = compare("https://example.org", "We read books.")
        self.assertEqual(s.pair(0, 1).wording.jaccard.reason, "no_vocabulary_first")
        self.assertEqual(s.pair(1, 0).content.first_coverage.reason, "no_vocabulary_second")

    def test_comparison_uses_prepared_terms(self):
        run = prepare_run(["The well-known artist paints a café.", "The artist paints a cafe."], check=True)
        report = calculate_similarity(calculate_run_statistics(run), check=True)
        a, b = run.passages
        for view, x, y in ((report.pair(0, 1).wording, a.wording_terms, b.wording_terms),
                           (report.pair(0, 1).content, a.content_terms, b.content_terms)):
            self.assertEqual(view.shared_count, len(set(x) & set(y)))
            self.assertEqual(view.union_count, len(set(x) | set(y)))

    def test_no_model_reuse_needed(self):
        a = "Green tea and black coffee."
        stats = calculate_run_statistics(prepare_run([a, "Green tea.", a], check=True), check=True)
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            report = calculate_similarity(stats, check=True)
            self.assertEqual(report.pair(1, 0).wording.first_coverage.value, 1)
            self.assertIs(report.inputs[0], report.inputs[2])
            self.assertEqual(report.metadata.statistics.preprocessing, stats.metadata.preprocessing)
