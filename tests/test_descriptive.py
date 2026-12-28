"""Run statistics can operate on prepared data without loading a language model."""

from dataclasses import FrozenInstanceError
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.measures import relative_frequency
from analysis.passage import ProcessedPassage, TextSpan, WordAlignment, WrittenWord
from analysis.run import ProcessedRun, prepare_run
from analysis.version import PreprocessingVersions


def single(text: str) -> ProcessedPassage:
    span = TextSpan(0, len(text))
    return ProcessedPassage(
        original_text=text,
        words=(WrittenWord(span, text, (text,)),),
        alignments=(WordAlignment(0, (), 0, 0),),
        sentences=(span,),
        paragraphs=(span,),
    )


def prepared(*items: ProcessedPassage) -> ProcessedRun:
    return ProcessedRun(items, (), (), PreprocessingVersions("a", "b", "c", "d"))


class TestDescriptiveStatistics(TestCase):
    def test_invalid_run(self):
        with self.assertRaises(ValueError):
            calculate_run_statistics(prepare_run(["", "Valid."]))

    def test_run_order(self):
        run = prepared(single("first"), single("second"), single("one"))
        result = calculate_run_statistics(run)
        self.assertEqual(result.passage_count, 3)
        self.assertEqual([s.lengths.character_count for s in result.passages], [5, 6, 3])

    def test_exact_duplicate_reuse(self):
        p = single("same")
        run = prepared(p, single("other"), p)
        with patch("analysis.descriptive.calculate_passage_statistics",
                   wraps=calculate_passage_statistics) as calculate:
            result = calculate_run_statistics(run)
        self.assertEqual(calculate.call_count, 2)
        self.assertIs(result.passages[0], result.passages[2])
        self.assertEqual(sum(s.lengths.word_count for s in result.passages), run.total_word_count)

    def test_no_preprocessing(self):
        run = prepared(single("cat"), single("dog"))
        with patch("analysis.run._prepare", side_effect=AssertionError("reparsed")):
            result = calculate_run_statistics(run)
        self.assertEqual(result.passages[0].lengths.average_word_length, 3)

    def test_immutable(self):
        output = calculate_run_statistics(prepared(single("a"), single("b")))
        with self.assertRaises(FrozenInstanceError):
            setattr(output, "passages", ())

    def test_repeatable_without_mutation(self):
        run = prepared(single("Hi"), single("Bye"))
        self.assertEqual(calculate_run_statistics(run), calculate_run_statistics(run))
        self.assertEqual(run.passages[0].original_text, "Hi")
        self.assertEqual(run.total_character_count, 5)

    def test_rates_use_written_words(self):
        p = single("well-known")
        output = calculate_passage_statistics(p)
        self.assertEqual(relative_frequency(1, output.lengths.word_count, 25), 25)
