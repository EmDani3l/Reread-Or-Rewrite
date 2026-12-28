"""Hand-calculated expectations. Each nonempty fixture paragraph is one sentence."""

from dataclasses import replace
from unittest import TestCase

from analysis.comparison_terms import build_comparison_terms
from analysis.descriptive import calculate_passage_statistics
from analysis.measures import format_metric
from analysis.passage import NumberExpression, ProcessedPassage, TextSpan, WrittenWord
from analysis.punctuation import classify_punctuation
from analysis.references import exclude_references, find_references
from analysis.statistics_version import STATISTICS_VERSION
from analysis.structure import align_words, extract_paragraphs, find_list_markers
from analysis.words import extract_word_spans


def prepared(text: str) -> ProcessedPassage:
    spans = extract_paragraphs(text)
    words = tuple(WrittenWord(s, s.extract(text), ()) for s in extract_word_spans(text))
    p = ProcessedPassage(text, words, sentences=spans, paragraphs=spans,
                         list_markers=find_list_markers(text))
    p = exclude_references(p, find_references(text))
    p = build_comparison_terms(replace(p, alignments=align_words(p)))
    return classify_punctuation(p)


def stats(text: str):
    return calculate_passage_statistics(prepared(text), check=True)


class TestStatisticsRegression(TestCase):
    def test_seven_words(self):
        s = stats("Apple apple apple banana banana orange pear.")
        v = s.vocabulary.wording
        self.assertEqual(s.lengths.word_count, 7)
        self.assertEqual((v.distinct_terms, v.highest_frequency), (4, 3))
        self.assertEqual((v.hapax_count, v.dis_legomena_count, v.additional_occurrences), (2, 1, 3))
        self.assertAlmostEqual(v.ttr or 0, 400 / 7)
        self.assertAlmostEqual(v.repetition_rate or 0, 300 / 7)
        self.assertEqual(v.entries[0].word_indices, (0, 1, 2))

    def test_empty_denominators(self):
        s = stats("")
        self.assertIsNone(s.vocabulary.wording.ttr)
        self.assertIsNone(s.punctuation.prose.rate("comma", 25))
        self.assertIsNone(s.spelling.dominant_share)
        self.assertIsNone(s.numerical.representations.share("digits"))
        self.assertIsNone(s.punctuation.pairs.parenthetical_word_counts.mean)
        self.assertEqual(format_metric(s.vocabulary.content.ttr), "N/A")

    def test_short(self):
        s = stats("Hello!")
        self.assertEqual(s.writing_habits.counts.rate("contraction", 25), 0)
        self.assertIsNone(s.vocabulary.wording.mattr.mean)
        self.assertEqual(s.punctuation.sentence_endings.share("exclamation"), 100)

    def test_multiple_terms_one_word(self):
        p = prepared("Bright-green grass.")
        words = (replace(p.words[0], content_terms=("bright", "green")), p.words[1])
        s = calculate_passage_statistics(replace(p, words=words), window_size=2, check=True)
        self.assertEqual(s.vocabulary.content.occurrence_word_indices, (0, 0, 1))
        self.assertEqual(s.vocabulary.content.window_word_indices(0), (0, 0))
        self.assertEqual(s.writing_habits.compounds.total, 1)

    def test_same_term_twice_in_one_word(self):
        p = prepared("Go-go.")
        word = replace(p.words[0], content_terms=("go", "go"))
        s = calculate_passage_statistics(replace(p, words=(word,)), check=True)
        self.assertEqual(s.vocabulary.content.entries[0].word_indices, (0, 0))
        self.assertEqual(s.vocabulary.wording.total_terms, 1)
        self.assertEqual(s.writing_habits.compounds.count("go-go"), 1)

    def test_contraction_evidence(self):
        text = "We don’t agree."
        s = stats(text)
        expanded = stats("We do not agree.")
        self.assertEqual(s.writing_habits.contractions.count("don't"), 1)
        self.assertEqual(expanded.writing_habits.contractions.total, 0)
        self.assertEqual(s.writing_habits.contractions.spans("don't")[0].extract(text), "don’t")
        self.assertIn("not", [e.term for e in s.vocabulary.content.entries])

    def test_spelling(self):
        s = stats("Colour, COLOR and colour.")
        self.assertEqual(s.spelling.mixed_pairs, (("colour", "color"),))
        self.assertEqual(s.spelling.british_percentage, 200 / 3)
        self.assertEqual(stats("Color").spelling.british_percentage, 0)

    def test_reference_counts(self):
        s = stats("See https://example.org/colour and contact me@example.com.")
        self.assertEqual(s.lengths.reference_word_indices, (1, 4))
        self.assertEqual(s.spelling.total, 0)
        self.assertEqual(s.writing_habits.counts.rate("email", 10), 2)

    def test_overlapping_numerical_attributes(self):
        span = TextSpan(0, 9)
        p = ProcessedPassage("$1,250.50", (WrittenWord(span, None, ()),),
                             sentences=(span,), paragraphs=(span,),
                             numbers=(NumberExpression(span, "digits"),))
        s = calculate_passage_statistics(
            classify_punctuation(replace(p, alignments=align_words(p))), check=True
        )
        self.assertEqual(s.numerical.expression_count, 1)
        self.assertEqual(dict(s.numerical.attributes.counts),
                         {"currency": 1, "decimal": 1, "thousands_separator": 1})
        self.assertIsNone(s.vocabulary.content.ttr)
        self.assertEqual(s.punctuation.prose.count("comma"), 0)

    def test_repeated_marks(self):
        t = stats("Wait... really?!").punctuation
        self.assertEqual((t.raw.total, t.prose.total, t.sequences.exact.total), (5, 3, 2))
        self.assertEqual(t.sentence_endings.counts, (("mixed", 1),))

    def test_nested(self):
        t = stats("“Read (this [small] note)!”").punctuation
        self.assertEqual(t.pairs.max_bracket_depth, 2)
        self.assertEqual(t.pairs.parenthetical_word_counts.values, (3,))
        self.assertEqual(t.sentence_endings.count("exclamation"), 1)

    def test_unicode_paragraphs_and_lists(self):
        s = stats("• Café au lait.\r\n\r\n- Thé vert.")
        self.assertEqual(s.paragraphs.words_per_paragraph.values, (3, 2))
        self.assertEqual(s.formatting.list_items.count("bullet"), 2)
        self.assertEqual(s.formatting.whitespace.count("line_break"), 2)
        self.assertEqual(s.formatting.whitespace.count("blank_line"), 1)

    def test_configured_window(self):
        s = calculate_passage_statistics(prepared("Cat cat dog dog."), window_size=2, check=True)
        self.assertEqual(s.metadata.statistics_version, STATISTICS_VERSION)
        self.assertEqual(s.metadata.window_size, 2)
        self.assertEqual(s.vocabulary.wording.mattr.values, (50, 100, 50))

    def test_unassigned(self):
        p = replace(prepared("Title"), sentences=())
        p = classify_punctuation(replace(p, alignments=align_words(p)))
        s = calculate_passage_statistics(p, check=True)
        self.assertEqual(s.sentences.unassigned_word_count, 1)
        self.assertEqual(s.punctuation.sentence_endings.total, 0)
