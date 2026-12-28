"""Hand-labelled terms isolate vocabulary arithmetic from model predictions."""

from collections import Counter
from dataclasses import FrozenInstanceError
from random import Random
from typing import Any, cast
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.passage import ProcessedPassage, TextSpan, WordAlignment, WrittenWord
from analysis.run import ProcessedRun, prepare_run
from analysis.version import PreprocessingVersions
from analysis.vocabulary import calculate_vocabulary


def labelled(*rows: tuple[str, str | None, tuple[str, ...]]) -> ProcessedPassage:
    text = " ".join(row[0] for row in rows)
    cursor = 0
    words = []
    links = []
    for i, (raw, wording, content) in enumerate(rows):
        end = cursor + len(raw)
        words.append(WrittenWord(TextSpan(cursor, end), wording, content))
        links.append(WordAlignment(i, (), 0, 0))
        cursor = end + 1
    blocks = (TextSpan(0, len(text)),) if text else ()
    return ProcessedPassage(text, tuple(words), sentences=blocks, paragraphs=blocks,
                            alignments=tuple(links))


def sample(text: str) -> ProcessedPassage:
    return labelled(*((term, term, (term,)) for term in text.split()))


def summary(text: str):
    return calculate_vocabulary(sample(text)).wording


FRUIT = "apple apple apple banana banana orange pear"


class TestFrequencyTables(TestCase):
    def test_worked_example(self):
        v = summary(FRUIT)
        self.assertEqual((v.total_terms, v.distinct_terms, v.highest_frequency), (7, 4, 3))
        self.assertEqual([(e.rank, e.term, e.frequency) for e in v.entries],
                         [(1, "apple", 3), (2, "banana", 2), (3, "orange", 1), (4, "pear", 1)])

    def test_deterministic_ties(self):
        for text in ("pear orange apple", "orange apple pear"):
            self.assertEqual([e.term for e in summary(text).entries], ["apple", "orange", "pear"])

    def test_exact_terms_keep_case_sensitive_math(self):
        v = summary("o(n) O(n)")
        self.assertEqual([e.term for e in v.entries], ["O(n)", "o(n)"])

    def test_top_limit(self):
        v = summary(FRUIT)
        self.assertEqual([e.term for e in v.top(2)], ["apple", "banana"])
        self.assertEqual(v.top(100), v.entries)

    def test_invalid_limits(self):
        v = summary(FRUIT)
        for k in (False, 0, -1, 1.1, "5"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                v.concentration(cast(Any, k))

    def test_case_preserved_in_original_forms(self):
        p = labelled(("Cat", "cat", ("cat",)), ("cat", "cat", ("cat",)),
                     ("Cat", "cat", ("cat",)), ("CAT", "cat", ("cat",)))
        entry = calculate_vocabulary(p).wording.entries[0]
        self.assertEqual(entry.original_forms, (("Cat", 2), ("CAT", 1), ("cat", 1)))

    def test_lemma_positions(self):
        p = labelled(("run", "run", ("run",)), ("the", "the", ()),
                     ("ran", "ran", ("run",)), ("running", "running", ("run",)))
        v = calculate_vocabulary(p)
        entry = v.content.entries[0]
        self.assertEqual(entry.word_indices, (0, 2, 3))
        self.assertEqual([p.words[i].span.extract(p.original_text) for i in entry.word_indices],
                         ["run", "ran", "running"])
        self.assertEqual(v.wording.distinct_terms, 4)
        self.assertEqual(v.content.distinct_terms, 1)

    def test_spelling_variants(self):
        p = labelled(("colour", "colour", ("color",)), ("color", "color", ("color",)))
        v = calculate_vocabulary(p)
        self.assertEqual(v.wording.distinct_terms, 2)
        self.assertEqual(v.content.entries[0].original_forms, (("color", 1), ("colour", 1)))

    def test_content_compound(self):
        p = labelled(("AI-generated", "ai-generated", ("ai", "generate")),)
        v = calculate_vocabulary(p)
        self.assertEqual(v.wording.total_terms, 1)
        self.assertEqual(v.content.total_terms, 2)
        for entry in v.content.entries:
            self.assertEqual(entry.word_indices, (0,))
            self.assertEqual(entry.original_forms, (("AI-generated", 1),))

    def test_duplicate_component(self):
        p = labelled(("go-go", "go-go", ("go", "go")),)
        entry = calculate_vocabulary(p).content.entries[0]
        self.assertEqual(entry.word_indices, (0, 0))
        self.assertEqual(entry.original_forms, (("go-go", 2),))
        self.assertEqual(entry.rate(10), 20)

    def test_negation_original(self):
        p = labelled(("don’t", "don't", ("not",)),)
        entry = calculate_vocabulary(p).content.entries[0]
        self.assertEqual((entry.term, entry.original_forms), ("not", (("don’t", 1),)))

    def test_rates_use_written_word_denominator(self):
        p = labelled(("the", "the", ()), ("cat", "cat", ("cat",)),
                     ("43", None, ()), ("cats", "cats", ("cat",)))
        v = calculate_vocabulary(p)
        entry = v.content.entries[0]
        self.assertEqual((entry.rate(), entry.rate(10), entry.rate(25)), (2, 5, 12.5))
        self.assertEqual(v.content.ttr, 50)
        self.assertEqual(v.wording.total_terms, 3)

    def test_excluded_source_positions(self):
        p = labelled(("cat", "cat", ("cat",)), ("43", None, ()), ("cat", "cat", ("cat",)))
        v = calculate_vocabulary(p)
        for view in (v.wording, v.content):
            self.assertEqual(view.occurrence_word_indices, (0, 2))
            self.assertEqual(view.entries[0].word_indices, (0, 2))

    def test_independent_views(self):
        v = calculate_vocabulary(labelled(("the", "the", ()), ("and", "and", ())))
        self.assertEqual(v.wording.ttr, 100)
        self.assertIsNone(v.content.ttr)
        self.assertEqual(v.content.entries, ())

    def test_immutable_results(self):
        with self.assertRaises(FrozenInstanceError):
            setattr(summary(FRUIT).entries[0], "term", "different")


class TestRepetitionAndDiversity(TestCase):
    def test_repeated_terms_and_occurrences(self):
        v = summary(FRUIT)
        self.assertEqual(v.distinct_repeated_terms, 2)
        self.assertEqual(v.repeated_occurrences, 5)
        self.assertEqual(v.additional_occurrences, 3)

    def test_frequency_of_frequencies(self):
        v = summary(FRUIT)
        self.assertEqual(v.frequency_distribution, ((1, 2), (2, 1), (3, 1)))
        self.assertEqual(v.terms_used_three_or_more, 1)

    def test_hapax_and_dis_legomena(self):
        v = summary(FRUIT)
        self.assertEqual(v.hapax_terms, ("orange", "pear"))
        self.assertEqual(v.dis_legomena_terms, ("banana",))
        self.assertEqual((v.hapax_count, v.dis_legomena_count), (2, 1))
        self.assertEqual((v.hapax_proportion, v.dis_legomena_proportion), (50, 25))

    def test_repetition_denominators(self):
        v = summary(FRUIT)
        self.assertEqual(v.ttr, 400 / 7)
        self.assertEqual(v.repetition_rate, 300 / 7)
        self.assertEqual(v.repeated_vocabulary_proportion, 50)

    def test_same_ttr_different_repetition(self):
        a = summary("a a a a a a a b c d")
        b = summary("a a a b b b c c d d")
        self.assertEqual(a.ttr, b.ttr)
        self.assertEqual(a.repetition_rate, b.repetition_rate)
        self.assertEqual(a.repeated_vocabulary_proportion, 25)
        self.assertEqual(b.repeated_vocabulary_proportion, 100)

    def test_all_distinct(self):
        v = summary("cat dog pear apple")
        self.assertEqual((v.ttr, v.repetition_rate, v.hapax_proportion), (100, 0, 100))
        self.assertEqual(v.repeated_occurrences, 0)

    def test_one_term_repeated(self):
        v = summary("cat " * 10)
        self.assertEqual((v.ttr, v.repetition_rate, v.repeated_vocabulary_proportion), (10, 90, 100))
        self.assertEqual(v.concentration(1).percentage, 100)

    def test_no_terms(self):
        v = summary("")
        self.assertEqual((v.total_terms, v.distinct_terms, v.additional_occurrences), (0, 0, 0))
        self.assertEqual((v.entries, v.frequency_distribution, v.hapax_terms), ((), (), ()))
        self.assertTrue(all(x is None for x in (
            v.ttr, v.repetition_rate, v.hapax_proportion, v.dis_legomena_proportion,
            v.repeated_vocabulary_proportion, v.highest_frequency, v.mattr.mean,
        )))

    def test_default_concentrations(self):
        v = summary(FRUIT)
        self.assertEqual([c.requested_terms for c in v.concentrations], [1, 5, 10, 20])
        self.assertEqual(v.concentrations[0].percentage, 300 / 7)

    def test_arbitrary_concentration(self):
        result = summary(FRUIT).concentration(2)
        self.assertEqual(result.occurrences, 5)
        self.assertEqual(result.percentage, 500 / 7)

    def test_short_ranking(self):
        c = summary("a b c").concentration(5)
        self.assertEqual((c.requested_terms, c.contributing_terms, c.percentage), (5, 3, 100))

    def test_empty_concentration(self):
        c = summary("").concentration(5)
        self.assertEqual((c.occurrences, c.contributing_terms), (0, 0))
        self.assertIsNone(c.percentage)

    def test_window_uses_source_order(self):
        v = calculate_vocabulary(sample("a a b c a"), window_size=2).wording
        self.assertEqual(v.mattr.values, (50, 100, 100, 100))

    def test_windows_across_gaps_and_components(self):
        p = labelled(("cat", "cat", ("cat",)), ("the", "the", ()),
                     ("43", None, ()), ("go-go", "go-go", ("go", "go")))
        views = calculate_vocabulary(p, window_size=2)
        self.assertEqual(views.content.window_word_indices(0), (0, 3))
        self.assertEqual(views.content.window_word_indices(1), (3, 3))
        self.assertEqual(views.content.mattr.values, (100, 50))
        self.assertEqual(views.wording.window_word_indices(1), (1, 3))

    def test_out_of_bounds_window(self):
        v = summary("cat")
        for index in (-1, 0):
            with self.assertRaises(IndexError):
                v.window_word_indices(index)

    def test_independent_window_availability(self):
        rows = [("and", "and", ())] * 24 + [("cat", "cat", ("cat",))]
        views = calculate_vocabulary(labelled(*rows))
        self.assertEqual(views.wording.mattr.mean, views.wording.ttr)
        self.assertIsNone(views.content.mattr.mean)

    def test_consistency_across_random_samples(self):
        random = Random(402)
        for _ in range(120):
            terms = random.choices("abcdefghijklmnopqrstuvwxyz", k=random.randint(1, 120))
            v = summary(" ".join(terms))
            expected = Counter(terms)
            self.assertEqual({e.term: e.frequency for e in v.entries}, expected)
            self.assertEqual(sum(e.frequency for e in v.entries), v.total_terms)
            self.assertEqual(sum(n * f for f, n in v.frequency_distribution), v.total_terms)
            self.assertAlmostEqual((v.ttr or 0) + (v.repetition_rate or 0), 100)
            self.assertAlmostEqual((v.hapax_proportion or 0) + (v.repeated_vocabulary_proportion or 0), 100)
            shares = [c.percentage or 0 for c in v.concentrations]
            self.assertEqual(shares, sorted(shares))
            for entry in v.entries:
                self.assertEqual(entry.word_indices, tuple(i for i, t in enumerate(terms) if t == entry.term))


class TestDescriptiveIntegration(TestCase):
    def test_phase_4a_statistics_unchanged(self):
        p = sample("apple pear pear")
        result = calculate_passage_statistics(p)
        self.assertEqual(result.lengths.word_lengths.values, (5, 4, 4))
        self.assertEqual(result.sentences.words_per_sentence.values, (3,))
        self.assertEqual(result.paragraphs.single_sentence_percentage, 100)
        self.assertEqual(result.vocabulary.wording.total_terms, 3)

    def test_run_reuse_and_shared_window(self):
        p, q = sample("cat cat dog"), sample("cat bird")
        run = ProcessedRun((p, q, p), (), (), PreprocessingVersions("a", "b", "c", "d"))
        results = calculate_run_statistics(run, window_size=2)
        self.assertIs(results.passages[0], results.passages[2])
        self.assertEqual([r.vocabulary.wording.mattr.mean for r in results.passages], [75, 100, 75])

    def test_no_extra_processing(self):
        p = sample("cat cat dog")
        with patch("analysis.run._prepare", side_effect=AssertionError("reparsed")):
            self.assertEqual(calculate_passage_statistics(p).vocabulary, calculate_vocabulary(p))

    def test_invalid_run(self):
        with self.assertRaises(ValueError):
            calculate_run_statistics(prepare_run(["", "Valid."]))
