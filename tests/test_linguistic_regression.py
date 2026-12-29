"""Hand-counted examples for the complete statistics interface."""

from dataclasses import asdict, replace
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_passage_statistics, calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.passage import LinguisticToken
from analysis.run import ProcessedRun
from analysis.structure import align_words

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def stats(*sentences, **kwargs):
    return calculate_passage_statistics(prepared(*sentences, **kwargs), check=True)


class TestLinguisticRegression(TestCase):
    def test_metadata(self):
        p = prepared("We like green tea.")
        s = calculate_run_statistics(ProcessedRun((p, p), (), (), None),
                                     discovery=DiscoveryConfig(3, 8), window_size=7, check=True)
        meta = asdict(s.metadata)
        self.assertEqual(meta["statistics_version"], "1.4.0")
        self.assertEqual(meta["discovery"], {"min_n": 3, "max_n": 8})
        self.assertEqual((meta["min_extended"], meta["max_extended"]), (6, 50))
        self.assertEqual(meta["window_size"], 7)
        self.assertEqual(meta["phrase_version"], s.passages[0].phrases.phrase_version)
        self.assertEqual(meta["pattern_version"], s.passages[0].phrases.pattern_version)
        self.assertEqual(s.metadata, s.passages[1].metadata)

    def test_pos_populations(self):
        p = prepared("The quick brown fox jumps over the lazy dog.")
        labels = "DET ADJ ADJ NOUN VERB ADP DET ADJ NOUN".split()
        tokens = tuple(LinguisticToken(w.span, w.wording or "", pos, pos)
                       for w, pos in zip(p.words, labels, strict=True))
        p = replace(p, tokens=tokens)
        s = calculate_passage_statistics(replace(p, alignments=align_words(p)), check=True)
        g = s.grammar
        self.assertEqual(dict(g.parts.pos.counts), {"DET": 2, "ADJ": 3, "NOUN": 2, "VERB": 1, "ADP": 1})
        self.assertEqual(g.adjectives.total, 3)
        self.assertEqual(g.parts.pos.share("ADJ"), 100 / 3)
        self.assertEqual(g.parts.pos.rate("ADJ", 25), 75 / 9)
        self.assertEqual([t.span.extract(p.original_text) for t in g.parts.tokens if t.pos == "ADJ"],
                         ["quick", "brown", "lazy"])

    def test_window_totals(self):
        s = stats("The cat sat on the mat.")
        self.assertEqual([t.total for t in s.discovery.wording], [5, 4, 3, 2])

    def test_separated_windows(self):
        s = stats("The cat sat, on the mat.", "We agree.")
        for view in (s.discovery.wording, s.discovery.normalised):
            self.assertEqual([t.total for t in view], [5, 2, 0, 0])

    def test_excluded_positions(self):
        s = stats("blue sky 43 high hill https://example.org green tea.", numbers=("43",))
        self.assertEqual(s.lengths.word_count, 8)
        self.assertEqual(s.discovery.at(2).positions,
                         {("blue", "sky"): (0,), ("high", "hill"): (3,), ("green", "tea"): (6,)})
        self.assertEqual(s.discovery.at(2).cell(("green", "tea")).rate(10), 10 / 8)

    def test_normalised_originals(self):
        s = stats("Beautiful\tcolours.", "beautiful  colors.")
        cell = s.discovery.at(2, "normalised").cell(("beautiful", "colors"))
        self.assertEqual(cell.original_forms, ("Beautiful\tcolours", "beautiful  colors"))
        self.assertEqual(cell.word_indices, ((0, 1), (2, 3)))

    def test_fixed_highlights(self):
        p = prepared("🙂 In addition, we agree.", "In\taddition, we disagree.")
        s = calculate_passage_statistics(p, check=True)
        matches = s.phrases.fixed.entry("in_addition").matches
        self.assertEqual([m.span.extract(p.original_text) for m in matches],
                         ["In addition", "In\taddition"])
        self.assertEqual(tuple(m.span for m in matches),
                         s.discovery.at(2).cell(("in", "addition")).spans)

    def test_pattern_highlights(self):
        p = prepared("It’s not about working harder.", "It’s about working smarter.")
        s = calculate_passage_statistics(p, check=True)
        m, = s.phrases.patterns.matches
        self.assertEqual(m.key, "not_about_but_about")
        self.assertEqual([a.extract(p.original_text) for a in m.sections],
                         ["working harder", "working smarter"])
        self.assertTrue(m.span.extract(p.original_text).startswith("It’s not"))
        self.assertNotIn(("harder", "it's"), s.discovery.at(2).positions)

    def test_overlaps(self):
        s = stats("Go go go go go go go.")
        self.assertEqual(s.discovery.at(3).cell(("go",) * 3).starts, (0, 1, 2, 3, 4))
        self.assertEqual(s.discovery.at(3).additional_occurrences, 4)
        self.assertEqual(s.discovery.at(3).repetition_rate, 80)

    def test_empty_populations(self):
        for s in (stats(""), stats("43", numbers=("43",)), stats("help@example.org")):
            self.assertIsNone(s.discovery.at(2).diversity)
            self.assertIsNone(s.grammar.composition.lexical_density)
            self.assertEqual(s.vocabulary.wording.total_terms, 0)

    def test_one_word(self):
        s = stats("Hello?!")
        self.assertEqual(s.vocabulary.wording.distinct_terms, 1)
        self.assertIsNone(s.discovery.at(2).repetition_rate)
        self.assertEqual(s.phrases.fixed.total, 0)

    def test_no_preprocessing(self):
        p = prepared("In addition, cats chase mice.")
        with patch("analysis.run._prepare", side_effect=AssertionError("reparsed")):
            s = calculate_run_statistics(ProcessedRun((p, p), (), (), None), check=True)
            self.assertEqual(s.phrase_rows()[0].values(), (1, 1))
            self.assertTrue(s.discovery.rows())
