"""Full English pipeline checks for Phase 5B."""

from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.preprocessing import prepare_passage
from analysis.run import prepare_run


class TestPhrasePipeline(TestCase):
    def test_fixed_variants(self):
        text = "It’s important to note the results. It is important to note the limitations."
        s = calculate_passage_statistics(prepare_passage(text), check=True)
        e = s.phrases.fixed.entry("it_is_important_to_note")
        self.assertEqual((e.count, e.distinct_variants), (2, 2))
        self.assertEqual([m.span.extract(text) for m in e.matches],
                         ["It’s important to note", "It is important to note"])

    def test_reframing(self):
        text = "It's not about working harder. It's about working smarter."
        s = calculate_passage_statistics(prepare_passage(text), check=True)
        m, = s.phrases.patterns.matches
        self.assertEqual(m.key, "not_about_but_about")
        self.assertEqual([a.extract(text) for a in m.sections], ["working harder", "working smarter"])
        self.assertEqual(s.phrases.patterns.sentence_coverage, 100)

    def test_number_in_slot(self):
        text = "It's not about spending $500, it's about spending $500 wisely."
        s = calculate_passage_statistics(prepare_passage(text), check=True)
        m, = s.phrases.patterns.matches
        self.assertEqual([a.extract(text) for a in m.sections], ["spending $500", "spending $500 wisely"])

    def test_reference_and_number_breaks(self):
        run = prepare_run(["For https://example.org example.", "As a 43 result.",
                           "For hello@example.org example."], check=True)
        result = calculate_run_statistics(run, check=True)
        self.assertEqual(result.phrase_rows(), ())

    def test_separate_paragraphs(self):
        p = prepare_passage("It is not speed.\r\n\r\nIt is accuracy.")
        self.assertEqual(calculate_passage_statistics(p, check=True).phrases.patterns.total, 0)

    def test_numbered_items(self):
        p = prepare_passage("1. In addition, read the report.\n2. In conclusion, we agree.")
        s = calculate_passage_statistics(p, check=True)
        self.assertEqual(s.phrases.fixed.openings.count("in_addition"), 1)
        self.assertEqual(s.phrases.fixed.openings.count("in_conclusion"), 1)

    def test_adjective_context(self):
        p = prepare_passage("A more reliable system is needed.")
        s = calculate_passage_statistics(p, check=True)
        self.assertEqual(s.phrases.patterns.counts.count("comparative_adj"), 1)
        self.assertEqual(s.grammar.adjectives.forms.count("reliable"), 1)

    def test_both_channels(self):
        text = "Rather than increasing costs, we reduced waste."
        s = calculate_passage_statistics(prepare_passage(text), check=True)
        self.assertEqual(s.phrases.fixed.counts.count("rather_than"), 1)
        self.assertEqual(s.phrases.patterns.counts.count("rather_than_clause"), 1)

    def test_run_order(self):
        a = "We value both speed and accuracy."
        run = prepare_run([a, "We value quality.", a], check=True)
        result = calculate_run_statistics(run, check=True)
        self.assertIs(result.passages[0].phrases, result.passages[2].phrases)
        self.assertEqual(result.phrase_rows("patterns")[0].values(), (1, 0, 1))

    def test_no_second_model_execution(self):
        run = prepare_run(["For example, consider this.", "We agree."])
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            report = calculate_run_statistics(run, check=True)
            row, = report.phrase_rows()
            self.assertEqual(row.key, "for_example")
            self.assertEqual(row.values(), (1, 0))
            self.assertEqual(row.values(10), (2.5, 0))
