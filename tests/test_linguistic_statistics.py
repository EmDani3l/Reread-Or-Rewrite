"""Composition, distributions, source order and corruption checks without spaCy."""

from dataclasses import replace
from unittest import TestCase

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.occurrences import occurrence_table
from analysis.passage import LinguisticToken, NumberExpression, ProcessedPassage, TextSpan, WrittenWord
from analysis.punctuation import classify_punctuation
from analysis.run import ProcessedRun
from analysis.statistics_consistency import StatisticsConsistencyError, check_passage_statistics
from analysis.statistics_version import STATISTICS_VERSION
from analysis.structure import align_words, extract_paragraphs, find_list_markers
from analysis.words import extract_word_spans


def passage(text: str, labels: str) -> ProcessedPassage:
    """Use one word per token and one sentence per paragraph for these fixtures."""
    spans = extract_word_spans(text)
    words = tuple(WrittenWord(s, s.extract(text).casefold(), ()) for s in spans)
    tokens = tuple(LinguisticToken(w.span, w.span.extract(text).casefold(), tag, "JJ" if tag == "ADJ" else tag)
                   for w, tag in zip(words, labels.split(), strict=True))
    paragraphs = extract_paragraphs(text)
    p = ProcessedPassage(text, words, tokens=tokens, sentences=paragraphs,
                         paragraphs=paragraphs, list_markers=find_list_markers(text))
    return classify_punctuation(replace(p, alignments=align_words(p)))


def grammar(text: str, labels: str):
    return calculate_passage_statistics(passage(text, labels), check=True).grammar


class TestLinguisticStatistics(TestCase):
    def test_density_example(self):
        g = grammar("The experienced researcher carefully analysed the complex results.",
                    "DET ADJ NOUN ADV VERB DET ADJ NOUN")
        c = g.composition
        self.assertEqual(c.classes.count("lexical"), 6)
        self.assertEqual(c.lexical_density, 75)
        self.assertEqual(c.function_percentage, 25)
        self.assertEqual(c.noun_percentage, 25)
        self.assertEqual((c.noun_to_verb, c.adjective_to_noun, c.adverb_to_verb), (2, 1, 1))
        self.assertEqual(g.adjectives.distinct_forms, 2)

    def test_nouns_include_names(self):
        c = grammar("Lee has read books.", "PROPN AUX VERB NOUN").composition
        self.assertEqual(c.noun_count, 2)
        self.assertEqual(c.verb_count, 1)
        self.assertEqual(c.noun_percentage, 50)

    def test_interjection(self):
        c = grammar("Oh we agree.", "INTJ PRON VERB").composition
        self.assertEqual(c.classes.count("other"), 1)
        self.assertEqual(c.lexical_density, 100 / 3)
        self.assertEqual(c.function_percentage, 100 / 3)

    def test_zero_versus_missing(self):
        c = grammar("A cat.", "DET NOUN").composition
        self.assertEqual(c.adjective_to_noun, 0)
        self.assertIsNone(c.noun_to_verb)
        self.assertIsNone(c.adverb_to_verb)
        self.assertIsNone(grammar("We agree.", "PRON VERB").composition.adjective_to_noun)

    def test_empty(self):
        g = grammar("", "")
        self.assertIsNone(g.composition.lexical_density)
        self.assertIsNone(g.composition.noun_percentage)
        self.assertIsNone(g.sentences.category("NOUN").with_percentage)
        self.assertEqual(g.sentences.opening_pos.total, 0)

    def test_sentence_distribution(self):
        g = grammar("Big red dogs.\n\nCats sleep.\n\nSmall birds.", "ADJ ADJ NOUN NOUN VERB ADJ NOUN")
        a = g.sentences.category("ADJ")
        self.assertEqual(a.counts.values, (2, 0, 1))
        self.assertEqual((a.counts.minimum, a.counts.maximum), (0, 2))
        self.assertEqual((a.counts.mean, a.counts.median), (1, 1))
        self.assertAlmostEqual(a.counts.standard_deviation or 0, (2/3)**0.5)
        self.assertEqual((a.with_count, a.without_count), (2, 1))
        self.assertEqual(a.with_percentage, 200/3)
        self.assertEqual(a.without_percentage, 100/3)

    def test_all_zero_sentences(self):
        g = grammar("Cats run.\n\nDogs sleep.", "NOUN VERB NOUN VERB")
        a = g.sentences.category("ADV")
        self.assertEqual(a.counts.values, (0, 0))
        self.assertEqual(a.without_percentage, 100)
        self.assertEqual(a.with_percentage, 0)

    def test_repeated_openings(self):
        text = "The cat.\n\nTHE dog."
        s = grammar(text, "DET NOUN DET NOUN").sentences
        self.assertEqual(s.opening_pos.counts, (("DET", 2),))
        self.assertEqual([a.extract(text) for a in s.opening_words.spans("the")], ["The", "THE"])

    def test_quoted_and_numbered(self):
        p = passage("1. “Read carefully.”", "NUM VERB ADV")
        quote = LinguisticToken(TextSpan(3, 4), "“", "PUNCT", "''")
        p = replace(p, tokens=(p.tokens[0], quote, *p.tokens[1:]))
        g = calculate_passage_statistics(replace(p, alignments=align_words(p)), check=True).grammar
        self.assertEqual(g.sentences.opening_words.counts, (("read", 1),))
        self.assertEqual(g.sentences.opening_pos.count("VERB"), 1)

    def test_numerical_opening(self):
        p = passage("43 reports.", "NUM NOUN")
        p = classify_punctuation(replace(p, numbers=(NumberExpression(p.words[0].span, "digits"),)))
        g = calculate_passage_statistics(p, check=True).grammar
        self.assertEqual(g.parts.pos.total, 1)
        self.assertEqual(g.sentences.opening_pos.count("NUM"), 1)
        self.assertEqual(g.sentences.opening_words.counts, (("43", 1),))

    def test_contraction_opening(self):
        p = passage("We’re ready.", "PRON ADJ")
        tokens = (LinguisticToken(TextSpan(0, 2), "we", "PRON", "PRP"),
                  LinguisticToken(TextSpan(2, 5), "be", "AUX", "VBP"), p.tokens[1])
        p = replace(p, tokens=tokens)
        g = calculate_passage_statistics(replace(p, alignments=align_words(p)), check=True).grammar
        self.assertEqual(g.sentences.opening_words.counts, (("we're", 1),))
        self.assertEqual(g.sentences.opening_words.spans("we're"), (TextSpan(0, 5),))
        self.assertEqual(g.sentences.opening_pos.count("PRON"), 1)

    def test_unassigned(self):
        p = replace(passage("Title", "NOUN"), sentences=())
        p = replace(p, alignments=align_words(p))
        g = calculate_passage_statistics(p, check=True).grammar
        self.assertEqual(g.sentences.category("NOUN").unassigned, 1)
        self.assertEqual(g.parts.pos.total, 1)

    def test_no_eligible_opening(self):
        g = grammar("Unknown.", "X")
        self.assertEqual(g.sentences.opening_pos.counts, (("none", 1),))
        self.assertEqual(g.sentences.opening_words.total, 0)

    def test_duplicates(self):
        p = passage("We agree.", "PRON VERB")
        run = ProcessedRun((p, p), (), (), None)
        a, b = calculate_run_statistics(run, check=True).passages
        self.assertIs(a.grammar, b.grammar)
        self.assertEqual(a.metadata.statistics_version, STATISTICS_VERSION)


class TestGrammarConsistency(TestCase):
    def setUp(self):
        self.p = passage("We read red books.", "PRON VERB ADJ NOUN")
        self.s = calculate_passage_statistics(self.p)
        self.g = self.s.grammar

    def reject(self, **changes):
        with self.assertRaises(StatisticsConsistencyError):
            check_passage_statistics(self.p, replace(self.s, grammar=replace(self.g, **changes)))

    def test_wrong_token(self):
        t = self.g.parts.tokens
        self.reject(parts=replace(self.g.parts, tokens=(replace(t[0], word_indices=(3,)), *t[1:])))

    def test_wrong_category(self):
        bad = occurrence_table([("ADJ", TextSpan(0, 2))], 4)
        self.reject(parts=replace(self.g.parts, pos=bad))

    def test_wrong_sentence(self):
        a = self.g.sentences.categories
        self.reject(sentences=replace(self.g.sentences, categories=(replace(a[0], unassigned=1), *a[1:])))

    def test_wrong_opening(self):
        self.reject(sentences=replace(self.g.sentences, opening_words=occurrence_table([], 4)))

    def test_wrong_ratio(self):
        self.reject(composition=replace(self.g.composition, noun_count=3))

    def test_wrong_reference(self):
        self.reject(groups=replace(self.g.groups, personal_references=occurrence_table([], 4)))

    def test_wrong_denominator(self):
        self.reject(parts=replace(self.g.parts, raw_pos=replace(self.g.parts.raw_pos, word_count=3)))
