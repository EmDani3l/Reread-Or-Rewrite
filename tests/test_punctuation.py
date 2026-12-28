"""Deterministic punctuation tests on existing spans, without spaCy."""

from dataclasses import replace
from typing import Literal
from unittest import TestCase

from analysis.comparison_terms import build_comparison_terms
from analysis.passage import (
    NumberExpression, ProcessedPassage, PunctuationMark, TextSpan, WrittenWord,
)
from analysis.punctuation import VERSION, classify_punctuation, punctuation_counts
from analysis.structure import align_words, find_list_markers
from analysis.words import extract_word_spans


def analyse(text: str, *numeric: str) -> ProcessedPassage:
    numbers = []
    cursor = 0
    for expression in numeric:
        start = text.index(expression, cursor)
        cursor = start + len(expression)
        form: Literal["digits", "spelled_out"] = (
            "digits" if any(c.isdigit() for c in expression) else "spelled_out"
        )
        numbers.append(NumberExpression(TextSpan(start, cursor), form))
    p = ProcessedPassage(
        text, tuple(WrittenWord(s, s.extract(text), ()) for s in extract_word_spans(text)),
        sentences=(TextSpan(0, len(text)),) if text else (),
        list_markers=find_list_markers(text), numbers=tuple(numbers),
    )
    p = build_comparison_terms(replace(p, alignments=align_words(p)))
    return classify_punctuation(p)


def roles(p: ProcessedPassage) -> list[str]:
    return [m.role for m in p.punctuation]


def terminal_positions(p: ProcessedPassage) -> list[int]:
    return [m.span.start for m in p.punctuation if m.is_sentence_terminal]


class TestPunctuationContexts(TestCase):
    def test_empty(self):
        for text in ("", " \r\n", "Hello world"):
            p = analyse(text)
            self.assertEqual(p.punctuation, ())
            self.assertFalse(punctuation_counts(p))

    def test_compatible_mark(self):
        mark = PunctuationMark(TextSpan(0, 1), "old")
        self.assertFalse(mark.is_sentence_terminal)
        self.assertIsNone(mark.spacing)

    def test_ordinary_marks(self):
        p = analyse("A, B; C: why? Yes! End.")
        self.assertEqual(punctuation_counts(p), {
            "comma": 1, "semicolon": 1, "colon": 1, "question": 1,
            "exclamation": 1, "full_stop": 1,
        })

    def test_three_views(self):
        text = "Dr. Smith paid $1,250.50. However, he wasn't satisfied."
        p = analyse(text, "$1,250.50")
        self.assertEqual(punctuation_counts(p, "raw"), {".": 4, ",": 2, "$": 1, "'": 1})
        self.assertEqual(punctuation_counts(p), {"full_stop": 2, "comma": 1})
        self.assertEqual(punctuation_counts(p, "specialised"), {
            "abbreviation": 1, "numeric_separator": 1, "decimal": 1,
            "currency": 1, "contraction": 1,
        })

    def test_protected_reference(self):
        p = analyse("Try https://example.com/a?x=1, then write to me@example.org.")
        self.assertEqual(punctuation_counts(p), {"comma": 1, "full_stop": 1})
        self.assertEqual(roles(p).count("email"), 2)
        self.assertEqual(roles(p).count("url"), 7)

    def test_reference_priority(self):
        p = analyse("See https://example.com/1.2.", "1.2")
        self.assertNotIn("decimal", roles(p))
        self.assertEqual(punctuation_counts(p), {"full_stop": 1})

    def test_balanced_url(self):
        p = analyse("(https://example.com/a_(b)).")
        self.assertEqual(len(p.punctuation_pairs), 1)
        self.assertTrue(p.punctuation_pairs[0].matched)

    def test_numeric_sign_percent(self):
        p = analyse("Change: -2.5%.", "-2.5%")
        self.assertEqual(roles(p), ["sentence", "numeric_sign", "decimal", "percentage", "sentence"])

    def test_numeric_hyphen(self):
        p = analyse("forty-three well-known", "forty-three")
        self.assertEqual(roles(p), ["numeric_hyphen", "compound_hyphen"])

    def test_list_markers(self):
        p = analyse("1. Start\n2) Read\n- End\n* Go\n• Finish.")
        self.assertEqual(roles(p).count("list_marker"), 5)
        self.assertFalse(p.punctuation_pairs)
        self.assertEqual(punctuation_counts(p), {"full_stop": 1})

    def test_technical_words(self):
        p = analyse("GPT-4, C++, C# and O(n-1).")
        self.assertEqual(roles(p).count("identifier"), 4)
        self.assertEqual(roles(p).count("mathematical"), 3)
        self.assertFalse(p.punctuation_pairs)
        self.assertEqual(punctuation_counts(p), {"comma": 2, "full_stop": 1})

    def test_arithmetic(self):
        p = analyse("5 - 3 = 2")
        self.assertEqual(roles(p), ["arithmetic", "arithmetic"])

    def test_slashes(self):
        self.assertEqual(punctuation_counts(analyse("and/or a\\b")), {"slash": 1, "backslash": 1})

    def test_symbols(self):
        p = analyse("& @ # % $ + = £")
        self.assertFalse(punctuation_counts(p))
        self.assertEqual(roles(p).count("symbol"), 8)

    def test_foreign_punctuation(self):
        p = analyse("Hello。")
        self.assertEqual(roles(p), ["unresolved"])
        self.assertEqual(punctuation_counts(p, "raw"), {"。": 1})

    def test_source_order(self):
        text = "🙂 Café,\r\n“Go!”"
        p = analyse(text)
        self.assertEqual([m.span.extract(text) for m in p.punctuation], list("🙂,“!”"))
        self.assertEqual([m.span.start for m in p.punctuation], [0, 6, 9, 12, 13])

    def test_contractions(self):
        p = analyse("I don't think he’d agree.")
        self.assertEqual(roles(p), ["contraction", "contraction", "sentence"])
        self.assertFalse(p.punctuation_pairs)

    def test_possessive_and_name(self):
        p = analyse("O'Connor's notes")
        p = classify_punctuation(replace(p, word_kinds=("possessive", "ordinary")))
        self.assertEqual(roles(p), ["word_apostrophe", "possessive"])

    def test_plural_possessive(self):
        p = analyse("students’ essays")
        p = classify_punctuation(replace(p, word_kinds=("possessive", "ordinary")))
        self.assertEqual(roles(p), ["possessive"])

    def test_unresolved_apostrophe(self):
        self.assertEqual(roles(analyse("John's car")), ["ambiguous_apostrophe"])

    def test_elision(self):
        self.assertEqual(roles(analyse("the '90s")), ["elision"])

    def test_measurement(self):
        self.assertEqual(roles(analyse("Height 5'10\"")), ["possible_measurement"] * 2)

    def test_idempotent(self):
        p = analyse("1. Don't (panic)...")
        result = classify_punctuation(p)
        self.assertEqual(p, result)
        self.assertEqual(result.punctuation_version, VERSION)
        for name in ("words", "tokens", "sentences", "alignments", "numbers"):
            self.assertIs(getattr(p, name), getattr(result, name))


class TestSequencesAndDashes(TestCase):
    def test_ellipsis(self):
        for text in ("...", "…", ".....", "……"):
            p = analyse(text)
            self.assertEqual(punctuation_counts(p), {"ellipsis": 1})
            self.assertEqual(p.punctuation_sequences[0].length, len(text))
            self.assertEqual(p.punctuation_sequences[0].span.extract(text), text)

    def test_extended_ellipsis(self):
        self.assertEqual(analyse("Wait....").punctuation_sequences[0].kind, "extended_ellipsis")

    def test_repeated(self):
        p = analyse("Wow!!! What??")
        self.assertEqual([s.kind for s in p.punctuation_sequences], ["repeated", "repeated"])
        self.assertEqual(punctuation_counts(p), {"exclamation": 3, "question": 2})

    def test_mixed(self):
        p = analyse("What?!?!")
        self.assertEqual(p.punctuation_sequences[0].kind, "mixed")
        self.assertEqual(terminal_positions(p), [7])

    def test_separate_runs(self):
        text = "Wait...?! No! No!"
        p = analyse(text)
        self.assertEqual([s.span.extract(text) for s in p.punctuation_sequences], ["...", "?!"])

    def test_no_runs_in_reference(self):
        p = analyse("See https://example.com/a...b!")
        self.assertFalse(p.punctuation_sequences)

    def test_hyphens(self):
        for mark in "-‐‑":
            p = analyse("long" + mark + "term")
            self.assertEqual(roles(p), ["compound_hyphen"])
            self.assertIsNone(p.punctuation[0].spacing)

    def test_prose_dash_variants(self):
        p = analyse("A - B – C — D")
        self.assertEqual(punctuation_counts(p), {"hyphen": 1, "en_dash": 1, "em_dash": 1})

    def test_spacing(self):
        cases = {"a — b": "both", "a—b": "neither", "a —b": "before", "a— b": "after"}
        for text, spacing in cases.items():
            self.assertEqual(analyse(text).punctuation[0].spacing, spacing)

    def test_double_hyphen(self):
        p = analyse("One -- two.")
        self.assertEqual(p.punctuation_sequences[0].spacing, "both")
        self.assertEqual(punctuation_counts(p, "raw")["-"], 2)
        self.assertEqual(punctuation_counts(p)["double_hyphen"], 1)

    def test_no_invented_ellipsis(self):
        p = analyse("One.. Two.")
        self.assertEqual(punctuation_counts(p), {"full_stop": 3})


class TestDelimitersAndTerminals(TestCase):
    def test_straight_and_curly(self):
        for text in ("'hello'", '"hello"', "‘hello’", "“hello”"):
            p = analyse(text)
            self.assertEqual(roles(p), ["open_quote", "close_quote"])
            self.assertTrue(p.punctuation_pairs[0].matched)

    def test_nested_dialogue(self):
        text = "“He told me, ‘I don't agree.’”"
        p = analyse(text)
        self.assertEqual([pair.depth for pair in p.punctuation_pairs], [1, 2])
        self.assertTrue(all(pair.matched for pair in p.punctuation_pairs))
        self.assertEqual(roles(p).count("contraction"), 1)
        self.assertEqual(terminal_positions(p), [text.index(".")])

    def test_nested_brackets(self):
        p = analyse("(see [figure {2}])")
        self.assertEqual([pair.depth for pair in p.punctuation_pairs], [1, 2, 3])
        self.assertTrue(all(pair.matched for pair in p.punctuation_pairs))

    def test_unmatched(self):
        p = analyse(") hello (")
        self.assertIsNone(p.punctuation_pairs[0].opening)
        self.assertIsNone(p.punctuation_pairs[1].closing)
        self.assertFalse(any(pair.matched for pair in p.punctuation_pairs))

    def test_wrong_closer(self):
        p = analyse("([)]")
        self.assertEqual([pair.matched for pair in p.punctuation_pairs], [False, True, False])

    def test_unmatched_quotes(self):
        self.assertFalse(analyse("“hello").punctuation_pairs[0].matched)
        self.assertFalse(analyse("hello”").punctuation_pairs[0].matched)

    def test_terminal_before_quotation(self):
        text = 'She asked, "Ready?"'
        self.assertEqual(terminal_positions(analyse(text)), [text.index("?")])

    def test_abbreviation_terminal(self):
        text = "Dr. Tan lives in the U.S. He works."
        second = text.index("He")
        p = replace(analyse(text), sentences=(TextSpan(0, second-1), TextSpan(second, len(text))))
        result = classify_punctuation(p)
        self.assertEqual(roles(result), ["abbreviation"] * 3 + ["sentence"])
        self.assertEqual(terminal_positions(result), [second-2, len(text)-1])
        self.assertIs(result.sentences, p.sentences)

    def test_no_forced_terminal(self):
        self.assertEqual(terminal_positions(analyse("Heading")), [])
        self.assertEqual(terminal_positions(analyse("Wait,")), [])

    def test_no_sentence_inference(self):
        p = replace(analyse("Wow!"), sentences=())
        self.assertEqual(terminal_positions(classify_punctuation(p)), [])

    def test_pair_offsets(self):
        text = "He wrote [test]."
        pair = analyse(text).punctuation_pairs[0]
        self.assertEqual(pair.opening, TextSpan(9, 10))
        self.assertEqual(pair.closing, TextSpan(14, 15))


class TestContextBoundaries(TestCase):
    def test_name_without_tag(self):
        self.assertEqual(roles(analyse("O'Connor")), ["word_apostrophe"])

    def test_uncertain_plural(self):
        self.assertEqual(roles(analyse("students' books")), ["ambiguous_apostrophe"])

    def test_end_quote_after_s(self):
        self.assertEqual(roles(analyse("'dogs' and cats.")), ["open_quote", "close_quote", "sentence"])

    def test_ellipsis_after_decimal(self):
        p = analyse("It costs 2.50...", "2.50")
        self.assertEqual(roles(p), ["decimal", "ellipsis", "ellipsis", "ellipsis"])
        self.assertEqual(punctuation_counts(p), {"ellipsis": 1})

    def test_terminal_after_list(self):
        self.assertEqual(terminal_positions(analyse("1. Finish!")), [9])
        self.assertEqual(terminal_positions(analyse("1. Finish")), [])

    def test_structural_boundary_without_punctuation(self):
        p = analyse("First\n\nLast")
        self.assertEqual(terminal_positions(p), [])
