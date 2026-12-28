"""Use explicit sentence boundaries so tests are independent of the English model."""

from dataclasses import replace
from unittest import TestCase

from analysis.descriptive import calculate_passage_statistics
from analysis.passage import ProcessedPassage, TextSpan, WrittenWord
from analysis.punctuation import classify_punctuation
from analysis.structure import align_words, extract_paragraphs
from analysis.words import extract_word_spans


def source(text: str, *sentences: str) -> ProcessedPassage:
    spans = []
    cursor = 0
    for sentence in sentences:
        start = text.index(sentence, cursor)
        cursor = start + len(sentence)
        spans.append(TextSpan(start, cursor))
    p = ProcessedPassage(
        text,
        tuple(WrittenWord(s, s.extract(text), ()) for s in extract_word_spans(text)),
        sentences=tuple(spans),
        paragraphs=extract_paragraphs(text),
    )
    return classify_punctuation(replace(p, alignments=align_words(p)))


def stats(text: str, *sentences: str):
    return calculate_passage_statistics(source(text, *sentences))


class TestWrittenLengths(TestCase):
    def test_characters(self):
        p = stats(" A\tb\r\nC\u00a0!")
        self.assertEqual(p.lengths.character_count, 9)
        self.assertEqual(p.lengths.character_count_without_whitespace, 4)

    def test_original_unicode(self):
        data = stats("🙂 Café Cafe\u0301")
        self.assertEqual(data.lengths.word_lengths.values, (4, 5))
        self.assertEqual(data.lengths.character_count, 12)

    def test_examples(self):
        p = stats("hello, don't well-known 43 children's!")
        self.assertEqual(p.lengths.word_lengths.values, (5, 5, 10, 2, 10))
        self.assertEqual(p.lengths.average_word_length, 6.4)
        self.assertEqual(p.lengths.word_count, 5)

    def test_original_before_normalisation(self):
        p = source("Straße")
        word = replace(p.words[0], wording="strasse", content_terms=("strasse",))
        result = calculate_passage_statistics(replace(p, words=(word,)))
        self.assertEqual(result.lengths.word_lengths.values, (6,))

    def test_excluded_words_still_count(self):
        p = source("the 43 cats")
        words = (p.words[0], replace(p.words[1], wording=None), p.words[2])
        result = calculate_passage_statistics(replace(p, words=words))
        self.assertEqual(result.lengths.word_lengths.values, (3, 2, 4))
        self.assertEqual(result.lengths.average_word_length_excluding_references, 3)

    def test_url_and_email(self):
        p = stats("Go https://example.com/news and help@example.org.")
        self.assertEqual(p.lengths.reference_word_indices, (1, 3))
        self.assertEqual(p.lengths.word_count, 4)
        self.assertEqual(p.lengths.average_word_length_excluding_references, 2.5)
        self.assertEqual(p.lengths.average_word_length, (2 + 24 + 3 + 16) / 4)

    def test_address_only(self):
        p = stats("a@example.org https://example.org")
        self.assertEqual(p.lengths.reference_word_indices, (0, 1))
        self.assertIsNone(p.lengths.average_word_length_excluding_references)
        self.assertIsNotNone(p.lengths.average_word_length)

    def test_no_address(self):
        p = stats("Two words.")
        self.assertEqual(p.lengths.reference_word_indices, ())
        self.assertEqual(p.lengths.average_word_length_excluding_references,
                         p.lengths.average_word_length)

    def test_length_bands(self):
        text = " ".join("a" * size for size in (1, 3, 4, 6, 7, 9, 10, 12, 13, 22))
        self.assertEqual(stats(text).lengths.word_length_bands, (
            ("1–3", 2), ("4–6", 2), ("7–9", 2), ("10–12", 2), ("13+", 2),
        ))

    def test_empty(self):
        p = stats("")
        self.assertEqual(p.lengths.word_count, 0)
        self.assertEqual(p.lengths.character_count, 0)
        self.assertIsNone(p.lengths.average_word_length)
        self.assertIsNone(p.lengths.average_word_length_excluding_references)
        self.assertEqual(sum(n for _, n in p.lengths.word_length_bands), 0)


class TestSentenceLengths(TestCase):
    def test_same_mean_different_variation(self):
        a = ("We checked the figures and waited.", "We reviewed the report and replied.")
        b = ("We waited.", "We checked the figures and reviewed the report and replied.")
        first = stats(" ".join(a), *a).sentences
        second = stats(" ".join(b), *b).sentences
        self.assertEqual(first.words_per_sentence.values, (6, 6))
        self.assertEqual(second.words_per_sentence.values, (2, 10))
        self.assertEqual(first.average_sentence_length, second.average_sentence_length)
        self.assertEqual(first.words_per_sentence.standard_deviation, 0)
        self.assertEqual(second.words_per_sentence.standard_deviation, 4)

    def test_sentence_bands(self):
        sizes = (1, 5, 6, 10, 11, 20, 21, 30, 31, 50)
        items = [" ".join(["go"] * size) + "." for size in sizes]
        result = stats(" ".join(items), *items).sentences
        self.assertEqual(result.words_per_sentence.values, sizes)
        self.assertEqual(result.sentence_length_bands, (
            ("1–5", 2), ("6–10", 2), ("11–20", 2), ("21–30", 2), ("31+", 2),
        ))

    def test_one_sentence(self):
        p = stats("Don't panic!", "Don't panic!")
        self.assertEqual(p.sentences.sentence_count, 1)
        self.assertEqual(p.sentences.average_sentence_length, 2)
        self.assertEqual(p.sentences.words_per_sentence.standard_deviation, 0)

    def test_no_recognised_sentence(self):
        p = stats("Heading")
        self.assertEqual(p.sentences.sentence_count, 0)
        self.assertEqual(p.sentences.unassigned_word_count, 1)
        self.assertIsNone(p.sentences.average_sentence_length)
        self.assertIsNone(p.sentences.words_per_sentence.standard_deviation)

    def test_partial_sentence_coverage(self):
        p = stats("1. !!!\nGo now.", "Go now.")
        self.assertEqual(p.lengths.word_count, 3)
        self.assertEqual(p.sentences.unassigned_word_count, 1)
        self.assertEqual(p.sentences.average_sentence_length, 2)

    def test_repeated_sentence_positions(self):
        p = source("Go. Go. Wait here.", "Go.", "Go.", "Wait here.")
        lengths = calculate_passage_statistics(p).sentences.words_per_sentence
        self.assertEqual(lengths.frequencies, ((1, 2), (2, 1)))
        self.assertEqual([p.sentences[i].start for i, value in enumerate(lengths.values)
                          if value == 1], [0, 4])

    def test_list_number_counts_as_written(self):
        p = stats("1. Read\n2) Edit drafts", "1. Read", "2) Edit drafts")
        self.assertEqual(p.sentences.words_per_sentence.values, (2, 3))
        self.assertEqual(p.paragraphs.words_per_paragraph.values, (5,))


class TestParagraphLengths(TestCase):
    def test_multiple_paragraphs(self):
        p = stats("Go. Stop.\n\nWait here now.", "Go.", "Stop.", "Wait here now.")
        self.assertEqual(p.paragraphs.words_per_paragraph.values, (2, 3))
        self.assertEqual(p.paragraphs.sentences_per_paragraph.values, (2, 1))
        self.assertEqual(p.paragraphs.average_paragraph_length, 2.5)
        self.assertEqual(p.paragraphs.average_sentences_per_paragraph, 1.5)
        self.assertEqual(p.paragraphs.single_sentence_count, 1)
        self.assertEqual(p.paragraphs.single_sentence_percentage, 50)

    def test_blank_lines_and_windows_endings(self):
        p = stats("One\r\nline.\r\n \t\r\nTwo.", "One\r\nline.", "Two.")
        self.assertEqual(p.paragraphs.paragraph_count, 2)
        self.assertEqual(p.paragraphs.single_sentence_percentage, 100)
        self.assertEqual(p.paragraphs.words_per_paragraph.values, (2, 1))

    def test_paragraph_without_words(self):
        p = stats("!!!\n\nGo.", "Go.")
        self.assertEqual(p.paragraphs.words_per_paragraph.values, (0, 1))
        self.assertEqual(p.paragraphs.sentences_per_paragraph.values, (0, 1))
        self.assertEqual(p.paragraphs.single_sentence_percentage, 50)

    def test_no_paragraphs(self):
        p = stats(" \n\t")
        self.assertEqual(p.paragraphs.paragraph_count, 0)
        self.assertIsNone(p.paragraphs.average_paragraph_length)
        self.assertIsNone(p.paragraphs.single_sentence_percentage)
        self.assertIsNone(p.paragraphs.average_sentences_per_paragraph)

    def test_missing_alignments(self):
        with self.assertRaises(ValueError):
            calculate_passage_statistics(replace(source("Test"), alignments=()))

    def test_invalid_link(self):
        p = source("Go.", "Go.")
        link = p.alignments[0]
        for bad in (replace(link, sentence_index=-1), replace(link, paragraph_index=2),
                    replace(link, word_index=1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                calculate_passage_statistics(replace(p, alignments=(bad,)))

    def test_crossing_paragraphs(self):
        with self.assertRaises(ValueError):
            stats("First\n\nSecond", "First\n\nSecond")
