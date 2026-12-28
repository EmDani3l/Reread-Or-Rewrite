"""End-to-end Phase 4 acceptance tests using the project's installed pipeline."""

from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.preprocessing import prepare_passage
from analysis.run import prepare_run
from analysis.statistics_consistency import check_run_statistics
from analysis.statistics_version import STATISTICS_VERSION


class TestStatisticsIntegration(TestCase):
    def test_requirements_comma_example(self):
        sentence = "Red, green and blue birds fly above the quiet park."
        plain = sentence.replace(",", "")
        texts = [" ".join([sentence] * (4 * n) + [plain] * n) for n in (1, 2)]
        run = prepare_run(texts, check=True)
        result = calculate_run_statistics(run, check=True)
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            for s, expected in zip(result.passages, ((50, 4), (100, 8)), strict=True):
                t = s.punctuation.prose
                self.assertEqual((s.lengths.word_count, t.count("comma")), expected)
                self.assertEqual((t.rate("comma", 10), t.rate("comma", 25)), (0.8, 2))
                self.assertEqual(t.rate("comma"), expected[1])

    def test_ambiguous_time_and_explicit_times(self):
        run = prepare_run(["10:30", "15:30", "10:30 AM"], check=True)
        a, b, c = calculate_run_statistics(run, check=True).passages
        self.assertEqual(a.numerical.categories.counts, (("ambiguous", 1),))
        self.assertEqual(a.numerical.clock_styles.total, 0)
        self.assertEqual(b.numerical.clock_styles.count("24_hour"), 1)
        self.assertEqual(c.numerical.clock_styles.count("am_pm"), 1)

    def test_numerical_exclusions(self):
        texts = ["43", "forty-three", "2 million", "2024-03-12", "10–20",
                 "Costs rose from $2 to 5 million."]
        report = calculate_run_statistics(prepare_run(texts, check=True), check=True)
        self.assertEqual([s.numerical.expression_count for s in report.passages], [1] * 6)
        self.assertEqual([s.numerical.representations.total for s in report.passages],
                         [1, 1, 1, 0, 0, 0])
        self.assertIsNone(report.passages[0].vocabulary.wording.ttr)

    def test_metadata(self):
        run = prepare_run(["Green grass.", "Blue skies."], check=True)
        result = calculate_run_statistics(run, check=True, window_size=2)
        self.assertEqual(result.metadata.preprocessing, run.versions)
        self.assertEqual(result.metadata.statistics_version, STATISTICS_VERSION)
        self.assertEqual(result.metadata.window_size, 2)
        for s in result.passages:
            self.assertEqual(s.metadata, result.metadata)
            self.assertEqual(s.vocabulary.content.mattr.window_size, 2)

    def test_duplicate_identity_and_input_order(self):
        run = prepare_run(["We agree.", "We disagree!", "We agree."], check=True)
        result = calculate_run_statistics(run, check=True)
        a, b, c = result.passages
        self.assertIs(a, c)
        self.assertIsNot(a, b)
        self.assertEqual(b.punctuation.prose.count("exclamation"), 1)
        self.assertEqual(a.punctuation.prose.count("exclamation"), 0)

    def test_no_reprocessing(self):
        p = prepare_passage("We don’t agree about the colour.")
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            a = calculate_passage_statistics(p)
            b = calculate_passage_statistics(p, check=True)
        self.assertEqual(a, b)
        self.assertEqual(a.writing_habits.contractions.count("don't"), 1)
        self.assertEqual(a.spelling.british.count("colour"), 1)

    def test_references_and_paragraphs(self):
        texts = ["• Read https://example.org.\r\n\r\n• Email me@example.org.",
                 "“Really?!” she asked (quietly)."]
        run = prepare_run(texts, check=True)
        s = calculate_run_statistics(run, check=True).passages[0]
        self.assertEqual(s.paragraphs.paragraph_count, 2)
        self.assertEqual(s.writing_habits.counts.count("url"), 1)
        self.assertEqual(s.writing_habits.counts.count("email"), 1)
        self.assertEqual(s.formatting.list_items.count("bullet"), 2)

    def test_checks_do_not_mutate_report(self):
        run = prepare_run(["One sentence.", "Two sentences. Another one."])
        report = calculate_run_statistics(run)
        check_run_statistics(run, report)
        self.assertEqual(report, calculate_run_statistics(run, check=True))
