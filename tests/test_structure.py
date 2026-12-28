"""Document structure tests independent of the installed language model."""

from dataclasses import replace
from unittest import TestCase

from analysis.passage import (
    LinguisticToken, NumberExpression, ProcessedPassage, TextSpan, WrittenWord,
)
from analysis.structure import (
    align_words, extract_paragraphs, extract_sentences, find_list_markers,
    sentence_rules,
)
from analysis.words import extract_word_spans


def source(text: str) -> ProcessedPassage:
    return ProcessedPassage(
        text,
        tuple(WrittenWord(s, s.extract(text), ()) for s in extract_word_spans(text)),
        paragraphs=extract_paragraphs(text),
        list_markers=find_list_markers(text),
    )


def segments(text: str, *starts: int) -> list[str]:
    passage = source(text)
    spans = extract_sentences(passage, starts, *sentence_rules(passage))
    return [s.extract(text) for s in spans]


def linked(text: str, *positions: tuple[int, int]):
    tokens = tuple(
        LinguisticToken(TextSpan(a, b), text[a:b], "X", "X") for a, b in positions
    )
    return align_words(replace(source(text), tokens=tokens))


class TestStructure(TestCase):
    def test_blank(self):
        self.assertEqual(extract_paragraphs(" \r\n\t\n"), ())
        self.assertEqual(segments(""), [])

    def test_single_break(self):
        for eol in ("\n", "\r", "\r\n"):
            text = f"Alpha{eol}Beta"
            self.assertEqual(extract_paragraphs(text), (TextSpan(0, len(text)),))

    def test_blank_lines(self):
        for gap in ("\n\n", "\r\r", "\r\n\r\n", "\n \t\n", "\n\n\n"):
            text = f"Alpha{gap}Beta"
            self.assertEqual([s.extract(text) for s in extract_paragraphs(text)],
                             ["Alpha", "Beta"])

    def test_trim_external_spaces(self):
        text = "\n  Café  noir \n\n\tTea \r\n"
        self.assertEqual([s.extract(text) for s in extract_paragraphs(text)],
                         ["Café  noir", "Tea"])

    def test_heading_forces_boundary(self):
        self.assertEqual(segments("Heading\n\nNo final stop"), ["Heading", "No final stop"])

    def test_single_break_is_optional(self):
        self.assertEqual(segments("Still\nhere"), ["Still\nhere"])
        self.assertEqual(segments("Still\nhere", 6), ["Still", "here"])

    def test_one_word_sentences(self):
        self.assertEqual(segments("Yes. No. Maybe.", 5, 9), ["Yes.", "No.", "Maybe."])

    def test_punctuation_only(self):
        self.assertEqual(segments("!!!"), [])
        self.assertEqual(segments("Hello. !!! Bye.", 7, 11), ["Hello.", "Bye."])

    def test_repeated_punctuation(self):
        self.assertEqual(segments("Really?! Yes!!!", 9), ["Really?!", "Yes!!!"])

    def test_numbers_count_as_words(self):
        self.assertEqual(segments("Answer. 43.", 8), ["Answer.", "43."])

    def test_bullets(self):
        text = "Tasks:\n- Read\n  * Edit\n\t• Save"
        self.assertEqual(segments(text), ["Tasks:", "- Read", "* Edit", "• Save"])
        self.assertEqual(len(extract_paragraphs(text)), 1)

    def test_numbered_markers(self):
        text = "1. Read\r\n  12) Write"
        markers = find_list_markers(text)
        self.assertEqual([m.span.extract(text) for m in markers], ["1.", "12)"])
        self.assertEqual([text[m.content_start] for m in markers], ["R", "W"])

    def test_false_markers(self):
        for text in ("3.14 units", "-5 degrees", "A - B", "1.No", "-  ", "a) Wait"):
            self.assertEqual(find_list_markers(text), ())

    def test_marker_stays_with_content(self):
        self.assertEqual(segments("1. Read", 1, 2, 3), ["1. Read"])

    def test_two_sentences_in_item(self):
        self.assertEqual(segments("- Read. Edit.", 2, 8), ["- Read.", "Edit."])

    def test_reference(self):
        text = "See https://example.com/a."
        self.assertEqual(segments(text, text.index("com")), [text])

    def test_numerical_interior(self):
        text = "2 million. Next."
        passage = replace(source(text), numbers=(NumberExpression(TextSpan(0, 9), "mixed"),))
        spans = extract_sentences(passage, [2, 11], *sentence_rules(passage))
        self.assertEqual([s.extract(text) for s in spans], ["2 million.", "Next."])

    def test_contraction(self):
        links = linked("I don't.", (0, 1), (2, 4), (4, 7), (7, 8))
        self.assertEqual([x.token_indices for x in links], [(0,), (1, 2)])

    def test_compound(self):
        links = linked("well-known", (0, 4), (4, 5), (5, 10))
        self.assertEqual(links[0].token_indices, (0, 1, 2))

    def test_shared_token(self):
        self.assertEqual([x.token_indices for x in linked("A B", (0, 3))],
                         [(0,), (0,)])

    def test_unmatched_word(self):
        links = linked("A B", (0, 1))
        self.assertEqual(links[1].token_indices, ())
        self.assertIsNone(links[1].sentence_index)

    def test_repeated_words(self):
        links = linked("Go go", (0, 2), (3, 5))
        self.assertEqual([x.word_index for x in links], [0, 1])
        self.assertEqual([x.token_indices for x in links], [(0,), (1,)])

    def test_unicode_offsets(self):
        text = "🙂 Café"
        links = linked(text, (0, 1), (2, 6))
        self.assertEqual(links[0].token_indices, (1,))

    def test_sentence_and_paragraph_indices(self):
        passage = source("Go. Stop.\n\nWait.")
        sentences = extract_sentences(passage, [4], *sentence_rules(passage))
        links = align_words(replace(passage, sentences=sentences))
        self.assertEqual([x.sentence_index for x in links], [0, 1, 2])
        self.assertEqual([x.paragraph_index for x in links], [0, 0, 1])
