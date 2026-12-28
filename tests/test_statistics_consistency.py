"""Deliberately damage one result at a time, without loading the model."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import (
    PassageStatistics, StatisticsError, calculate_passage_statistics, calculate_run_statistics,
)
from analysis.occurrences import occurrence_table
from analysis.passage import NumberExpression, ProcessedPassage, TextSpan, WrittenWord
from analysis.punctuation import classify_punctuation
from analysis.run import ProcessedRun
from analysis.statistics_consistency import (
    StatisticsConsistencyError, check_passage_statistics, check_run_statistics,
)
from analysis.structure import align_words
from analysis.version import PreprocessingVersions


def source() -> ProcessedPassage:
    text = "Red, red — blue... 43!"
    span = TextSpan(0, len(text))
    words = (WrittenWord(TextSpan(0, 3), "red", ("red",)),
             WrittenWord(TextSpan(5, 8), "red", ("red",)),
             WrittenWord(TextSpan(11, 15), "blue", ("blue",)),
             WrittenWord(TextSpan(19, 21), None, ()))
    p = ProcessedPassage(text, words, sentences=(span,), paragraphs=(span,),
                         numbers=(NumberExpression(words[-1].span, "digits"),),
                         spacy_version="test", model_version="en", linguistic_version="v1")
    return classify_punctuation(replace(p, alignments=align_words(p)))


class TestStatisticsChecks(TestCase):
    def setUp(self):
        self.p = source()
        self.s = calculate_passage_statistics(self.p, window_size=2)
        self.run = ProcessedRun((self.p, self.p), (), (), PreprocessingVersions.from_passage(self.p))

    def reject(self, result: PassageStatistics):
        with self.assertRaises(StatisticsConsistencyError) as caught:
            check_passage_statistics(self.p, result)
        self.assertNotIn("Red", str(caught.exception))

    def test_valid(self):
        check_passage_statistics(self.p, self.s)
        self.assertEqual(calculate_passage_statistics(self.p, window_size=2, check=True), self.s)

    def test_optional(self):
        with patch("analysis.descriptive.check_passage_statistics") as check:
            calculate_passage_statistics(self.p)
            check.assert_not_called()
            result = calculate_passage_statistics(self.p, check=True)
            check.assert_called_once_with(self.p, result)

    def test_version(self):
        self.reject(replace(self.s, metadata=replace(self.s.metadata, statistics_version="stale")))

    def test_character_count(self):
        self.reject(replace(self.s, lengths=replace(self.s.lengths, character_count=42)))

    def test_sentence(self):
        self.reject(replace(self.s, sentences=replace(self.s.sentences, unassigned_word_count=3)))

    def test_paragraph(self):
        self.reject(replace(self.s, paragraphs=replace(self.s.paragraphs, single_sentence_count=0)))

    def test_length_bands(self):
        self.reject(replace(self.s, lengths=replace(self.s.lengths, word_length_bands=())))

    def test_reference_indices(self):
        self.reject(replace(self.s, lengths=replace(self.s.lengths, reference_word_indices=(-1,))))

    def test_word_indices(self):
        v = self.s.vocabulary
        bad = replace(v.content, occurrence_word_indices=(0, 1, 99))
        self.reject(replace(self.s, vocabulary=replace(v, content=bad)))

    def test_word_positions_even_when_totals_match(self):
        v = self.s.vocabulary
        a, b = v.wording.entries
        bad = replace(v.wording, entries=(replace(a, word_indices=(0, 2)), b))
        self.reject(replace(self.s, vocabulary=replace(v, wording=bad)))

    def test_variants(self):
        v = self.s.vocabulary
        a, b = v.wording.entries
        bad = replace(v.wording, entries=(replace(a, original_forms=(("red", 2),)), b))
        self.reject(replace(self.s, vocabulary=replace(v, wording=bad)))

    def test_rare_terms(self):
        v = self.s.vocabulary
        for bad in (replace(v.content, hapax_terms=("red",)),
                    replace(v.content, dis_legomena_terms=()),
                    replace(v.content, frequency_distribution=((1, 3),))):
            self.reject(replace(self.s, vocabulary=replace(v, content=bad)))

    def test_mattr(self):
        v = self.s.vocabulary
        bad = replace(v.content, mattr=replace(v.content.mattr, values=(50.0, 50.0)))
        self.reject(replace(self.s, vocabulary=replace(v, content=bad)))

    def test_invalid_evidence(self):
        for span in (TextSpan(-1, 0), TextSpan(2, 2), TextSpan(4, 99)):
            bad = occurrence_table([("x", span)], self.p.word_count)
            self.reject(replace(self.s, formatting=replace(self.s.formatting, whitespace=bad)))

    def test_denominator(self):
        f = self.s.formatting
        self.reject(replace(self.s, formatting=replace(f, case=replace(f.case, word_count=3))))

    def test_total(self):
        h = self.s.writing_habits
        self.reject(replace(self.s, writing_habits=replace(h, counts=replace(h.counts, total=1))))

    def test_contraction_breakdown(self):
        h = self.s.writing_habits
        bad = occurrence_table([("confirmed_contraction", self.p.words[0].span)], 4)
        self.reject(replace(self.s, writing_habits=replace(h, counts=bad)))

    def test_spelling_evidence(self):
        bad = occurrence_table([("colour", self.p.words[0].span)], 4)
        self.reject(replace(self.s, spelling=replace(self.s.spelling, british=bad)))

    def test_mismatched_list(self):
        bad = occurrence_table([("bullet", TextSpan(0, 1))], 4)
        self.reject(replace(self.s, formatting=replace(self.s.formatting, list_items=bad)))

    def test_number_count(self):
        bad = replace(self.s.numerical, categories=occurrence_table([], 4))
        self.reject(replace(self.s, numerical=bad))

    def test_number_indices(self):
        bad = replace(self.s.numerical, numerical_word_indices=(3, 3))
        self.reject(replace(self.s, numerical=bad))

    def test_wrong_representation(self):
        bad = occurrence_table([("mixed", self.p.words[3].span)], 4)
        self.reject(replace(self.s, numerical=replace(self.s.numerical, representations=bad)))

    def test_prose_count(self):
        self.reject(replace(self.s, punctuation=replace(self.s.punctuation, prose=occurrence_table([], 4))))

    def test_prose_position_with_correct_count(self):
        t = self.s.punctuation
        bad = occurrence_table(
            ((key, TextSpan(0, 1) if key == "comma" else span)
             for key, group in t.prose.rows for span in group), self.p.word_count
        )
        self.assertEqual(bad.counts, t.prose.counts)
        self.reject(replace(self.s, punctuation=replace(t, prose=bad)))

    def test_mixed_spelling_pairs(self):
        bad = replace(self.s.spelling, mixed_pairs=(("colour", "color"),))
        self.reject(replace(self.s, spelling=bad))

    def test_spacing(self):
        t = self.s.punctuation
        bad = replace(t.dashes, spacing=occurrence_table([], 4))
        self.reject(replace(self.s, punctuation=replace(t, dashes=bad)))

    def test_sequence_length(self):
        t = self.s.punctuation
        bad = replace(t.sequences, lengths=replace(t.sequences.lengths, maximum=100))
        self.reject(replace(self.s, punctuation=replace(t, sequences=bad)))

    def test_sentence_ending(self):
        bad = replace(self.s.punctuation, sentence_endings=occurrence_table([], 4))
        self.reject(replace(self.s, punctuation=bad))

    def test_run_count(self):
        report = calculate_run_statistics(self.run)
        with self.assertRaises(StatisticsConsistencyError):
            check_run_statistics(self.run, replace(report, passages=report.passages[:1]))

    def test_run_settings(self):
        report = calculate_run_statistics(self.run)
        bad = replace(report, metadata=replace(report.metadata, window_size=3))
        with self.assertRaisesRegex(StatisticsConsistencyError, "Text 1"):
            check_run_statistics(self.run, bad)

    def test_duplicate_checked_once(self):
        target = "analysis.statistics_consistency.check_passage_statistics"
        with patch(target, wraps=check_passage_statistics) as check:
            report = calculate_run_statistics(self.run, check=True)
            self.assertEqual(check.call_count, 1)
            self.assertIs(report.passages[0], report.passages[1])

    def test_duplicate_copy_detected(self):
        report = calculate_run_statistics(self.run)
        a, b = report.passages
        with self.assertRaisesRegex(StatisticsConsistencyError, "Text 2"):
            check_run_statistics(self.run, replace(report, passages=(a, replace(b))))

    def test_calculation_error(self):
        run = replace(self.run, passages=(self.p, replace(self.p)))
        with patch("analysis.descriptive.calculate_passage_statistics",
                   side_effect=[self.s, RuntimeError("private")]):
            with self.assertRaises(StatisticsError) as caught:
                calculate_run_statistics(run)
        self.assertEqual(caught.exception.passage_number, 2)
        self.assertNotIn("private", str(caught.exception))
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)

    def test_bad_window_rejected_before_work(self):
        with patch("analysis.descriptive.calculate_passage_statistics") as worker:
            for value in (0, -1, True):
                with self.assertRaises(ValueError):
                    calculate_run_statistics(self.run, window_size=value)
            worker.assert_not_called()
