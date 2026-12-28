"""Phase 4C statistics with real word classifications and hand-labelled boundaries."""

from dataclasses import FrozenInstanceError, replace
from unittest import TestCase

from analysis.comparison_terms import build_comparison_terms
from analysis.descriptive import calculate_passage_statistics
from analysis.occurrences import occurrence_table
from analysis.passage import LinguisticToken, ProcessedPassage, TextSpan, WrittenWord
from analysis.punctuation import classify_punctuation
from analysis.references import exclude_references, find_references
from analysis.structure import align_words, extract_paragraphs, find_list_markers
from analysis.words import extract_word_spans


def stats(text: str, *tokens: LinguisticToken):
    words = tuple(WrittenWord(s, s.extract(text), ()) for s in extract_word_spans(text))
    p = ProcessedPassage(
        text, words, tokens=tokens, paragraphs=extract_paragraphs(text),
        sentences=extract_paragraphs(text),
        list_markers=find_list_markers(text),
    )
    p = exclude_references(p, find_references(text))
    p = build_comparison_terms(replace(p, alignments=align_words(p)))
    return calculate_passage_statistics(classify_punctuation(p))


class TestOccurrenceTable(TestCase):
    def test_rank_and_source_order(self):
        a, b, c, d = (TextSpan(i, i+1) for i in range(4))
        t = occurrence_table([("b", b), ("c", c), ("a", a), ("b", d)], 4)
        self.assertEqual(t.counts, (("b", 2), ("a", 1), ("c", 1)))
        self.assertEqual(t.spans("b"), (b, d))
        self.assertEqual(t.spans("missing"), ())

    def test_frequencies(self):
        t = occurrence_table([("hit", TextSpan(0, 1))], 3)
        self.assertEqual(t.rate("hit"), 1)
        self.assertEqual(t.rate("hit", 10), 10/3)
        self.assertEqual(t.rate(unit=25), 25/3)
        self.assertEqual(t.rate("absent", 25), 0)
        self.assertEqual(t.share("hit", denominator=3), 100/3)

    def test_missing_population(self):
        t = occurrence_table([], 0)
        self.assertEqual(t.total, 0)
        self.assertIsNone(t.rate(unit=10))
        self.assertIsNone(t.share("absent"))
        self.assertEqual(t.share("absent", denominator=4), 0)

    def test_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            setattr(occurrence_table([], 0), "total", 3)


class TestWritingHabits(TestCase):
    def test_contraction_breakdown(self):
        h = stats("She's here and we don't agree.").writing_habits
        self.assertEqual(h.counts.count("contraction"), 2)
        self.assertEqual(h.counts.count("confirmed_contraction"), 1)
        self.assertEqual(h.counts.count("ambiguous_contraction"), 1)
        self.assertEqual(h.contractions.total, 2)

    def test_variants_preserve_source(self):
        text = "Don't stop. DON’T stop."
        h = stats(text).writing_habits
        self.assertEqual(h.contractions.counts, (("don't", 2),))
        self.assertEqual([s.extract(text) for s in h.contractions.spans("don't")],
                         ["Don't", "DON’T"])

    def test_possessive_and_unresolved(self):
        token = LinguisticToken(TextSpan(4, 6), "'s", "PART", "POS")
        h = stats("John's book by O'Neil", token).writing_habits
        self.assertEqual(h.counts.count("possessive"), 1)
        self.assertEqual(h.counts.count("unresolved"), 1)
        self.assertEqual(h.contractions.total, 0)

    def test_compounds(self):
        h = stats("Well-known well‑known long-term").writing_habits
        self.assertEqual(h.counts.count("compound"), 3)
        self.assertEqual(h.compounds.counts, (("well-known", 2), ("long-term", 1)))

    def test_technical_and_initialisms(self):
        s = stats("C++ O(n) A12 U.S.A.")
        self.assertEqual(s.writing_habits.counts.count("technical"), 3)
        self.assertEqual(s.writing_habits.counts.count("dotted_initialism"), 1)
        self.assertEqual(s.formatting.case.total, 0)

    def test_addresses_once_per_word(self):
        text = "See https://example.org/colour and me@color.com."
        s = stats(text)
        self.assertEqual(s.writing_habits.counts.count("url"), 1)
        self.assertEqual(s.writing_habits.counts.count("email"), 1)
        self.assertEqual(s.formatting.case.total, 2)
        self.assertEqual(s.spelling.total, 0)
        self.assertEqual(s.writing_habits.counts.rate("url", 10), 10/4)

    def test_case(self):
        table = stats("NASA naïve École iPhone No-one 345").formatting.case
        self.assertEqual(dict(table.counts), {
            "uppercase": 1, "lowercase": 1, "initial_capital": 2, "mixed_case": 1,
        })
        self.assertEqual(table.share("initial_capital"), 40)

    def test_lists(self):
        t = stats("1. One\n2) Two\n• Three\n- Four").formatting.list_items
        self.assertEqual(dict(t.counts), {"bullet": 2, "numbered": 2})

    def test_whitespace(self):
        text = "One   two\r\n \t\r\nthree\rfour\n"
        t = stats(text).formatting.whitespace
        self.assertEqual(dict(t.counts),
                         {"repeated_spaces": 1, "tab": 1, "line_break": 4, "blank_line": 1})
        self.assertEqual(t.spans("repeated_spaces")[0].extract(text), "   ")
        self.assertEqual(t.spans("blank_line")[0].extract(text), " \t\r\n")

    def test_spelling_shares(self):
        s = stats("Colour colour COLOR theatre.").spelling
        self.assertEqual((s.total, s.distinct_british, s.distinct_american), (4, 2, 1))
        self.assertEqual(s.british_percentage, 75)
        self.assertEqual(s.american_percentage, 25)
        self.assertEqual(s.dominant_share, 75)
        self.assertEqual(s.mixed_pairs, (("colour", "color"),))

    def test_different_pairs(self):
        s = stats("Colour center").spelling
        self.assertEqual(s.dominant_share, 50)
        self.assertEqual(s.mixed_pairs, ())

    def test_match_only_exact_forms(self):
        s = stats("discolour colorful colour-coded").spelling
        self.assertIsNone(s.british_percentage)
        self.assertIsNone(s.american_percentage)
        self.assertIsNone(s.dominant_share)

    def test_source_spelling_survives_content_normalisation(self):
        text = "ORGANISATION organisation organization"
        s = stats(text)
        self.assertEqual(s.spelling.british.count("organisation"), 2)
        self.assertEqual(s.spelling.british.spans("organisation")[0].extract(text), "ORGANISATION")
        self.assertEqual(s.vocabulary.content.entries[0].frequency, 3)
