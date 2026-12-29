"""Grammatical counting and source evidence using hand-labelled tokens."""

from dataclasses import FrozenInstanceError, replace
from unittest import TestCase

from analysis.descriptive import calculate_passage_statistics
from analysis.grammar import ELIGIBLE
from analysis.passage import LinguisticToken, NumberExpression, ProcessedPassage, TextSpan, WrittenWord
from analysis.punctuation import classify_punctuation
from analysis.structure import align_words, find_list_markers
from analysis.words import extract_word_spans


def analyse(text: str, *items: tuple[str, str, str, str], number: str = ""):
    words = tuple(WrittenWord(s, s.extract(text).casefold(), ()) for s in extract_word_spans(text))
    tokens = []
    cursor = 0
    for raw, pos, tag, lemma in items:
        start = text.index(raw, cursor)
        cursor = start + len(raw)
        tokens.append(LinguisticToken(TextSpan(start, cursor), lemma, pos, tag))
    numbers = ()
    if number:
        a = text.index(number)
        numbers = (NumberExpression(TextSpan(a, a + len(number)), "digits"),)
    spans = (TextSpan(0, len(text)),) if words else ()
    p = ProcessedPassage(text, words, sentences=spans, paragraphs=spans, numbers=numbers,
                         tokens=tuple(tokens), list_markers=find_list_markers(text))
    p = classify_punctuation(replace(p, alignments=align_words(p)))
    return calculate_passage_statistics(p, check=True).grammar.parts


class TestGrammar(TestCase):
    def test_contraction(self):
        parts = analyse("I don't write.", ("I", "PRON", "PRP", "I"), ("do", "AUX", "VBP", "do"),
                        ("n't", "PART", "RB", "not"), ("write", "VERB", "VB", "write"),
                        (".", "PUNCT", ".", "."))
        self.assertEqual((parts.pos.word_count, parts.pos.total, parts.raw_pos.total), (3, 4, 5))
        self.assertEqual(parts.pos.share("VERB"), 25)
        self.assertEqual(parts.pos.rate("VERB", 10), 10 / 3)
        self.assertEqual(parts.pos.rate("VERB", 25), 25 / 3)
        self.assertEqual([t.word_indices for t in parts.tokens], [(0,), (1,), (1,), (2,), ()])

    def test_possessive(self):
        parts = analyse("John's", ("John", "PROPN", "NNP", "John"), ("'s", "PART", "POS", "'s"))
        self.assertEqual(dict(parts.pos.counts), {"PROPN": 1, "PART": 1})
        self.assertEqual(parts.tokens[1].word_indices, (0,))

    def test_compound(self):
        parts = analyse("high-speed", ("high", "ADJ", "JJ", "high"), ("-", "PUNCT", "HYPH", "-"),
                        ("speed", "NOUN", "NN", "speed"))
        self.assertEqual(parts.pos.total, 2)
        self.assertEqual(parts.tokens[0].word_indices, parts.tokens[2].word_indices)
        self.assertEqual(parts.excluded.count("punctuation"), 1)

    def test_shared_token_counted_once(self):
        parts = analyse("New York", ("New York", "PROPN", "NNP", "New York"))
        self.assertEqual(parts.tokens[0].word_indices, (0, 1))
        self.assertEqual(parts.pos.count("PROPN"), 1)

    def test_function_words_retained(self):
        parts = analyse("the and of", ("the", "DET", "DT", "the"),
                        ("and", "CCONJ", "CC", "and"), ("of", "ADP", "IN", "of"))
        self.assertEqual(parts.pos.total, 3)

    def test_adjective_forms(self):
        parts = analyse("Large larger largest large", ("Large", "ADJ", "JJ", "large"),
                        ("larger", "ADJ", "JJR", "large"), ("largest", "ADJ", "JJS", "large"),
                        ("large", "ADJ", "JJ", "large"))
        adj = parts.category("ADJ")
        self.assertEqual((adj.total, adj.distinct_forms, adj.distinct_lemmas), (4, 3, 1))
        self.assertEqual((adj.repeated_form_occurrences, adj.repeated_lemma_occurrences), (1, 3))
        self.assertEqual(adj.forms.counts[0], ("large", 2))
        self.assertEqual(adj.degree.share("base"), 50)
        self.assertEqual(adj.degree.share("superlative"), 25)
        self.assertEqual(adj.degree.share("comparative"), 25)

    def test_original_form(self):
        text = "Café CAFÉ"
        parts = analyse(text, ("Café", "NOUN", "NN", "café"), ("CAFÉ", "NOUN", "NN", "café"))
        spans = parts.category("NOUN").forms.spans("café")
        self.assertEqual([s.extract(text) for s in spans], ["Café", "CAFÉ"])

    def test_missing_lemma(self):
        parts = analyse("They run", ("They", "PRON", "PRP", "-PRON-"), ("run", "VERB", "VB", ""))
        self.assertEqual([t.lemma for t in parts.tokens], ["they", "run"])

    def test_noun_number(self):
        parts = analyse("cat cats Lee Smiths", ("cat", "NOUN", "NN", "cat"),
                        ("cats", "NOUN", "NNS", "cat"), ("Lee", "PROPN", "NNP", "Lee"),
                        ("Smiths", "PROPN", "NNPS", "Smith"))
        for pos in ("NOUN", "PROPN"):
            self.assertEqual(dict(parts.category(pos).number.counts), {"singular": 1, "plural": 1})

    def test_verb_forms(self):
        tags = ("VB", "VBD", "VBG", "VBN", "VBP", "VBZ")
        forms = ("write", "wrote", "writing", "written", "write", "writes")
        parts = analyse(" ".join(forms), *((w, "VERB", tag, "write") for w, tag in zip(forms, tags)))
        self.assertEqual(dict(parts.category("VERB").tags.counts), dict.fromkeys(tags, 1))
        self.assertEqual(parts.category("VERB").lemmas.counts, (("write", 6),))

    def test_auxiliary_separate(self):
        parts = analyse("have been analysed", ("have", "AUX", "VBP", "have"),
                        ("been", "AUX", "VBN", "be"), ("analysed", "VERB", "VBN", "analyse"))
        self.assertEqual(parts.category("VERB").total, 1)
        self.assertEqual(parts.category("AUX").total, 2)

    def test_ly_adverbs(self):
        parts = analyse("Friendly quickly fast", ("Friendly", "ADJ", "JJ", "friendly"),
                        ("quickly", "ADV", "RB", "quickly"), ("fast", "ADV", "RB", "fast"))
        self.assertEqual(parts.ly_adverbs.counts, (("quickly", 1),))
        self.assertEqual(parts.ly_percentage, 50)

    def test_adverb_degree(self):
        parts = analyse("why faster fastest", ("why", "ADV", "WRB", "why"),
                        ("faster", "ADV", "RBR", "fast"), ("fastest", "ADV", "RBS", "fast"))
        self.assertEqual(dict(parts.category("ADV").degree.counts),
                         {"comparative": 1, "superlative": 1, "wh": 1})

    def test_unfamiliar_fine_tag(self):
        parts = analyse("blue", ("blue", "ADJ", "other", "blue"))
        self.assertEqual(parts.category("ADJ").degree.count("other"), 1)

    def test_references(self):
        parts = analyse("Try https://example.org or me@example.org.",
                        ("Try", "VERB", "VB", "try"), ("https://example.org", "PROPN", "NNP", "url"),
                        ("or", "CCONJ", "CC", "or"), ("me@example.org", "NOUN", "NN", "email"))
        self.assertEqual(parts.excluded.count("reference"), 2)
        self.assertEqual(parts.pos.total, 2)

    def test_number_and_list_marker(self):
        parts = analyse("1. Buy 43 books", ("1", "NUM", "CD", "1"), (".", "PUNCT", ".", "."),
                        ("Buy", "VERB", "VB", "buy"), ("43", "NUM", "CD", "43"),
                        ("books", "NOUN", "NNS", "book"), number="43")
        self.assertEqual(dict(parts.excluded.counts), {"list_marker": 2, "numerical": 1})
        self.assertEqual(parts.raw_pos.count("NUM"), 2)
        self.assertEqual(parts.pos.count("NUM"), 0)

    def test_exclusion_types(self):
        parts = analyse("word * ?", ("word", "X", "XX", "word"), (" ", "SPACE", "_SP", " "),
                        ("*", "SYM", "SYM", "*"), ("?", "PUNCT", ".", "?"))
        self.assertEqual(dict(parts.excluded.counts),
                         {"unknown": 1, "space": 1, "symbol": 1, "punctuation": 1})
        self.assertIsNone(parts.pos.share("NOUN"))

    def test_raw_numeral_without_recognition(self):
        parts = analyse("seven", ("seven", "NUM", "CD", "seven"))
        self.assertEqual(parts.pos.count("NUM"), 1)

    def test_all_categories_empty(self):
        parts = analyse("")
        for key in ELIGIBLE:
            self.assertEqual(parts.category(key).forms.total, 0)
        self.assertIsNone(parts.ly_percentage)
        self.assertIsNone(parts.pos.rate("ADJ", 25))
        with self.assertRaises(KeyError):
            parts.category("INVALID")

    def test_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            setattr(analyse(""), "tokens", ())
