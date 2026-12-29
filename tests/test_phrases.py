"""Fixed phrases are consecutive written words with intact source evidence."""

from unittest import TestCase

from analysis.phrases import match_phrases

if __package__:
    from .phrase_fixtures import stream, summary
else:
    from phrase_fixtures import stream, summary


class TestFixedPhrases(TestCase):
    def test_case_whitespace_and_original(self):
        text = "“IN   \tOTHER\nWords,” we agree."
        m, = match_phrases(stream(text))
        self.assertEqual(m.span.extract(text), "IN   \tOTHER\nWords")
        self.assertEqual(m.key, "in_other_words")
        self.assertEqual(m.anchors, (m.span,))
        self.assertEqual(m.sections, ())
        self.assertTrue(m.sentence_opening)

    def test_leftmost_longest(self):
        text = "Due to the fact that costs rose, we left due to delays."
        self.assertEqual([m.key for m in match_phrases(stream(text))],
                         ["due_to_the_fact_that", "due_to"])

    def test_nested_prefix(self):
        self.assertEqual(summary("In addition to X, in addition to Y.").fixed.counts.counts,
                         (("in_addition_to", 2),))

    def test_longer_opinion(self):
        s = summary("As far as I know, this works.").fixed
        self.assertEqual(s.counts.counts, (("as_far_as_i_know", 1),))

    def test_disjoint_repetitions(self):
        s = summary("For example for example for example.").fixed
        self.assertEqual(s.total, 3)
        self.assertEqual(s.openings.total, 1)
        self.assertEqual([m.word_indices for m in s.matches], [(0, 1), (2, 3), (4, 5)])

    def test_mixed_apostrophes(self):
        s = summary("It's important to note this.", "IT’S IMPORTANT TO NOTE that.").fixed
        e = s.entry("it_is_important_to_note")
        self.assertEqual(e.variants.counts, (("it's important to note", 2),))
        self.assertEqual(e.count, 2)

    def test_explicit_variants(self):
        s = summary("To summarise, it is worth noting.", "To summarize, it's worth noting.").fixed
        self.assertEqual(s.entry("to_summarise").distinct_variants, 2)
        self.assertEqual(s.entry("it_is_worth_noting").distinct_variants, 2)
        self.assertEqual(s.total, 4)

    def test_no_accidental_fuzzy_matching(self):
        for text in ("For examples", "In my conclusion", "rather-than", "as a direct result",
                     "the results indicated", "therein conclusion", "as a resulting factor"):
            with self.subTest(text=text):
                self.assertEqual(match_phrases(stream(text)), ())

    def test_interior_punctuation(self):
        for mark in (",", ".", ":", "…", "—", "(", "/", "!", "“", ";"):
            self.assertFalse(match_phrases(stream(f"for{mark} example")))

    def test_terminal_punctuation(self):
        for text in ("For example!", "“For example”", "For example—read.", "(For example)"):
            self.assertEqual(summary(text).fixed.counts.count("for_example"), 1)

    def test_sentence_boundary_without_punctuation(self):
        self.assertFalse(match_phrases(stream("In", "conclusion")))

    def test_list_item_boundary(self):
        self.assertFalse(match_phrases(stream("- In\n- conclusion")))

    def test_paragraph_boundary(self):
        self.assertFalse(match_phrases(stream("In\n\n", "conclusion")))

    def test_exclusions_do_not_bridge(self):
        self.assertFalse(match_phrases(stream("As a 43 result", numbers=("43",))))
        self.assertFalse(match_phrases(stream("For a@b.com example")))
        self.assertFalse(match_phrases(stream("For https://example.org example")))

    def test_fixed_and_pattern_retained(self):
        s = summary("Rather than waiting, we left.")
        self.assertEqual(s.fixed.counts.count("rather_than"), 1)
        self.assertEqual(s.patterns.counts.count("rather_than_clause"), 1)

    def test_numbered_marker_skipped(self):
        s = summary("1. In conclusion, we agree.")
        self.assertEqual(s.fixed.entry("in_conclusion").opening_count, 1)
        self.assertEqual(s.fixed.matches[0].word_indices, (1, 2))
