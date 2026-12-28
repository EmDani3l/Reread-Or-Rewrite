"""Exercise the complete preprocessing pipeline with the installed English model."""

from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.preprocessing import prepare_passage
from analysis.punctuation import punctuation_counts
from analysis.run import prepare_run


class TestStylePipeline(TestCase):
    def test_wording_and_spelling(self):
        p = prepare_passage("We don't use the same colour. They prefer color.")
        s = calculate_passage_statistics(p)
        self.assertEqual(s.writing_habits.contractions.count("don't"), 1)
        self.assertEqual(s.spelling.mixed_pairs, (("colour", "color"),))
        self.assertEqual(s.vocabulary.wording.total_terms, len(p.wording_terms))
        self.assertEqual(s.vocabulary.content.total_terms, len(p.content_terms))

    def test_numerical_categories(self):
        for text, key in (("43", "digits"), ("forty-three", "spelled_out"),
                          ("10:30", "ambiguous"), ("15:30", "time"),
                          ("2024-03-12", "date"),
                          ("10–20", "range"), ("2 million", "mixed")):
            with self.subTest(text=text):
                p = prepare_passage(text)
                s = calculate_passage_statistics(p)
                self.assertEqual(s.numerical.categories.counts, ((key, 1),))
                self.assertEqual(s.numerical.numerical_word_count, p.word_count)
                self.assertEqual(s.writing_habits.compounds.total, 0)

    def test_range_is_one_expression(self):
        p = prepare_passage("Costs rose from $2 to 5 million.")
        n = calculate_passage_statistics(p).numerical
        self.assertEqual(n.categories.counts, (("mixed_range", 1),))
        self.assertEqual(n.representations.total, 0)
        self.assertEqual(n.connectors.count("to"), 1)

    def test_accepted_spans_are_conserved(self):
        p = prepare_passage("At 10:30 a.m. we counted 43 books, then twenty more.")
        if p.numerical_analysis is None:
            self.fail("The prepared passage has no numerical analysis.")
        n = calculate_passage_statistics(p).numerical
        spans = [s for _, group in n.categories.rows for s in group]
        self.assertCountEqual(spans, [x.span for x in p.numerical_analysis.expressions])
        self.assertEqual(n.representations.total, len(p.numbers))

    def test_prose_and_endings(self):
        p = prepare_passage("“Really?!” she asked. We didn't reply…")
        s = calculate_passage_statistics(p).punctuation
        self.assertEqual(dict(s.prose.counts), punctuation_counts(p))
        self.assertEqual(dict(s.raw.counts), punctuation_counts(p, "raw"))
        self.assertEqual(dict(s.specialised.counts), punctuation_counts(p, "specialised"))
        self.assertEqual(s.sentence_endings.total, len(p.sentences))

    def test_references_and_lists(self):
        p = prepare_passage("1. Visit https://example.org.\r\n2. Email me@example.org.")
        s = calculate_passage_statistics(p)
        self.assertEqual(s.formatting.list_items.count("numbered"), 2)
        self.assertEqual(s.formatting.whitespace.count("line_break"), 1)
        self.assertEqual(s.writing_habits.counts.count("email"), 1)
        self.assertEqual(s.writing_habits.counts.count("url"), 1)

    def test_positions_and_rates(self):
        text = "We don’t agree, do we?"
        p = prepare_passage(text)
        s = calculate_passage_statistics(p)
        spans = s.writing_habits.contractions.spans("don't")
        self.assertEqual([span.extract(text) for span in spans], ["don’t"])
        self.assertEqual(s.punctuation.prose.rate("comma", 25), 25 / p.word_count)

    def test_duplicate_reuse_without_reanalysis(self):
        run = prepare_run(["Cats sleep.", "Dogs bark!", "Cats sleep."], check=True)
        with patch("analysis.preprocessing.get_nlp", side_effect=AssertionError("reparsed")):
            results = calculate_run_statistics(run)
        first, second, last = results.passages
        self.assertIs(first, last)
        self.assertEqual(second.punctuation.prose.count("exclamation"), 1)
        self.assertEqual(first.punctuation.prose.count("exclamation"), 0)
