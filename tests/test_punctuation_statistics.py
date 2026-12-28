"""Phase 4C must preserve the three Phase 3.6C counting conventions."""

from dataclasses import replace
from typing import Literal
from unittest import TestCase

from analysis.comparison_terms import build_comparison_terms
from analysis.passage import NumberExpression, ProcessedPassage, TextSpan, WrittenWord
from analysis.punctuation import classify_punctuation, punctuation_counts
from analysis.punctuation_statistics import calculate_punctuation
from analysis.structure import align_words, find_list_markers
from analysis.words import extract_word_spans


def prepared(*sentences: str, number: str = ""):
    text = " ".join(sentences)
    spans = []
    cursor = 0
    for value in sentences:
        spans.append(TextSpan(cursor, cursor + len(value)))
        cursor += len(value) + 1
    numbers = ()
    if number:
        start = text.index(number)
        numbers = (NumberExpression(TextSpan(start, start + len(number)), "digits"),)
    p = ProcessedPassage(
        text, tuple(WrittenWord(s, s.extract(text), ()) for s in extract_word_spans(text)),
        sentences=tuple(spans), numbers=numbers, list_markers=find_list_markers(text),
    )
    return classify_punctuation(build_comparison_terms(replace(p, alignments=align_words(p))))


def summary(*sentences: str):
    return calculate_punctuation(prepared(*sentences))


class TestPunctuationStatistics(TestCase):
    def test_existing_views(self):
        views: tuple[Literal["raw", "prose", "specialised"], ...] = ("raw", "prose", "specialised")
        for text in ("Well-known... what?! Yes!!", "Text -- fine. Really…", "“Wait (here)!”",
                     "Mr. Lee isn't here.", "https://example.org/a?x=1, a@b.org!", "- item"):
            p = prepared(text)
            result = calculate_punctuation(p)
            for view in views:
                with self.subTest(text=text, view=view):
                    self.assertEqual(dict(getattr(result, view).counts), punctuation_counts(p, view))

    def test_specialised_number(self):
        p = prepared("We paid $1,000.50.", number="$1,000.50")
        s = calculate_punctuation(p)
        self.assertEqual(s.raw.count("."), 2)
        self.assertEqual(s.prose.counts, (("full_stop", 1),))
        self.assertEqual(s.specialised.count("decimal"), 1)
        self.assertEqual(s.specialised.count("numeric_separator"), 1)
        self.assertEqual(s.specialised.count("currency"), 1)

    def test_rates(self):
        s = summary("Wait, please!")
        self.assertEqual(s.prose.rate(unit=25), 25)
        self.assertEqual(s.raw.rate("!", 10), 5)
        self.assertEqual(s.prose.share("comma"), 50)

    def test_empty(self):
        s = summary()
        self.assertIsNone(s.prose.rate(unit=10))
        self.assertIsNone(s.dashes.spacing.share("both"))
        self.assertIsNone(s.sequences.lengths.maximum)
        self.assertEqual(s.sentence_endings.total, 0)
        self.assertIsNone(s.pairs.parenthetical_word_counts.mean)

    def test_dash_types(self):
        s = summary("A - B – C — D -- E --- F")
        self.assertEqual(dict(s.dashes.types.counts), {
            "hyphen": 1, "en_dash": 1, "em_dash": 1, "double_hyphen": 1, "dash_run": 1,
        })
        self.assertEqual(s.dashes.spacing.count("both"), 5)
        self.assertEqual(s.raw.count("-"), 6)
        self.assertEqual(s.prose.total, 5)

    def test_dash_spacing(self):
        s = summary("A—B —C— D — E")
        self.assertEqual(dict(s.dashes.spacing.counts),
                         {"before": 1, "after": 1, "both": 1, "neither": 1})
        self.assertEqual(s.dashes.spacing.share("both"), 25)

    def test_compound_and_bullet_are_not_dashes(self):
        s = summary("- Well-known examples")
        self.assertEqual(s.dashes.types.total, 0)
        self.assertEqual(s.specialised.count("compound_hyphen"), 1)
        self.assertEqual(s.specialised.count("list_marker"), 1)

    def test_exact_sequences(self):
        s = summary("Hi!!! What?? Really?! Again!!!")
        self.assertEqual(dict(s.sequences.kinds.counts),
                         {"mixed": 1, "repeated_exclamation": 2, "repeated_question": 1})
        self.assertEqual(s.sequences.exact.count("!!!"), 2)
        self.assertEqual(s.sequences.lengths.values, (3, 2, 2, 3))
        self.assertEqual(s.sequences.lengths.maximum, 3)
        self.assertEqual(s.sequences.lengths.mean, 2.5)

    def test_ellipses(self):
        s = summary("Well...", "Also…", "Yes....", "Ah……")
        self.assertEqual(s.raw.count("."), 7)
        self.assertEqual(s.prose.count("ellipsis"), 4)
        self.assertEqual(s.sequences.kinds.count("extended_ellipsis"), 2)
        self.assertEqual(s.sequences.kinds.count("ellipsis"), 2)
        self.assertEqual(s.sentence_endings.count("ellipsis"), 4)

    def test_quoted_endings(self):
        text = '“What?!”'
        s = summary(text, "(Really?)", '"Yes!"')
        self.assertEqual(dict(s.sentence_endings.counts),
                         {"mixed": 1, "question": 1, "exclamation": 1})
        self.assertEqual(s.sentence_endings.spans("mixed")[0].extract(text), "?!")

    def test_ending_distribution(self):
        t = summary("Yes.", "Really??", "Good!!!", "No mark", "Wait...").sentence_endings
        self.assertEqual(t.total, 5)
        self.assertEqual(dict(t.counts), {"full_stop": 1, "repeated_question": 1,
                                         "repeated_exclamation": 1, "none": 1, "ellipsis": 1})
        self.assertEqual(t.share("none"), 20)

    def test_terminal_abbreviation(self):
        s = summary("We met Dr.")
        self.assertEqual(s.prose.count("full_stop"), 0)
        self.assertEqual(s.sentence_endings.count("full_stop"), 1)

    def test_unmarked_sentence(self):
        s = summary("No mark")
        self.assertEqual(s.sentence_endings.spans("none"), (TextSpan(0, 7),))

    def test_matched_quotes(self):
        s = summary("“Outer ‘inner’ words” and \"again\".")
        self.assertEqual(dict(s.pairs.quotes.counts), {"double_quote": 2, "single_quote": 1})
        self.assertEqual(dict(s.pairs.quote_styles.counts), {"straight": 1, "curly": 2})
        self.assertEqual(s.pairs.max_quote_depth, 2)
        self.assertEqual(s.pairs.nested.count("quote"), 1)

    def test_unmatched_delimiters(self):
        pairs = summary("] Hi (there “yes").pairs
        self.assertEqual(pairs.unmatched.total, 3)
        self.assertEqual(pairs.quotes.total + pairs.brackets.total, 0)
        self.assertEqual(pairs.max_bracket_depth, 0)

    def test_nested_brackets(self):
        pairs = summary("(one [two {three}]) (four)").pairs
        self.assertEqual(dict(pairs.brackets.counts),
                         {"parenthesis": 2, "square_bracket": 1, "curly_bracket": 1})
        self.assertEqual(pairs.max_bracket_depth, 3)
        self.assertEqual(pairs.nested.count("bracket"), 2)
        self.assertEqual(pairs.parenthetical_word_counts.values, (3, 1))

    def test_separate_families(self):
        pairs = summary("“Example (here)”").pairs
        self.assertEqual((pairs.max_bracket_depth, pairs.max_quote_depth), (1, 1))
        self.assertEqual(pairs.nested.total, 0)

    def test_parenthetical_length(self):
        text = "(one (two three) four) ()"
        pairs = summary(text).pairs
        self.assertEqual(pairs.parenthetical_word_counts.values, (4, 2, 0))
        self.assertEqual(pairs.parenthetical_word_counts.mean, 2)
        self.assertEqual(pairs.brackets.spans("parenthesis")[1].extract(text), "(two three)")
