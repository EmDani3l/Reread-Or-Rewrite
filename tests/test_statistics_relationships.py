"""Properties under input transformations and the complete inputs for Phase 6."""

from itertools import combinations, permutations
from unittest import TestCase

from analysis.descriptive import calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.phrase_filters import PhraseQuery
from analysis.run import ProcessedRun

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def analyse(*passages, **kwargs):
    return calculate_run_statistics(ProcessedRun(passages, (), (), None), check=True, **kwargs)


class TestStatisticsRelationships(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = prepared("Cats chase mice.")
        cls.b = prepared("Cats chase birds.")
        cls.c = prepared("Dogs chase birds.")
        cls.report = analyse(cls.a, cls.b, cls.c)

    def test_word_inputs(self):
        a, b, _ = self.report.passages
        words = [{e.term: e.frequency for e in s.vocabulary.wording.entries} for s in (a, b)]
        self.assertEqual(words[0], {"cats": 1, "chase": 1, "mice": 1})
        self.assertEqual(words[0].keys() & words[1].keys(), {"cats", "chase"})
        self.assertEqual(len(words[0].keys() | words[1].keys()), 4)

    def test_frequency_inputs_retain_repetitions(self):
        a, b = analyse(prepared("Cats chase cats."), self.b).passages
        for v in (a.vocabulary.wording, a.vocabulary.content):
            self.assertEqual({e.term: e.frequency for e in v.entries}, {"cats": 2, "chase": 1})
        self.assertEqual(b.vocabulary.wording.total_terms, 3)

    def test_pair_union_is_separate_from_run_union(self):
        table = self.report.discovery.at(2)
        a, b, _ = table.indexes
        self.assertEqual(len(a.positions.keys() | b.positions.keys()), 3)
        self.assertEqual(table.union, 4)
        self.assertEqual((table.shared, table.partial, table.universal), (2, 2, 0))
        self.assertEqual(table.exclusive, (1, 0, 1))
        self.assertEqual(table.row(("chase", "birds")).counts, (0, 1, 1))

    def test_disjoint_and_unavailable(self):
        table = self.report.discovery.at(2)
        self.assertTrue(table.indexes[0].distinct and table.indexes[2].distinct)
        self.assertEqual(table.shared_count(0, 2), 0)
        empty = self.report.discovery.at(4)
        self.assertEqual(empty.shared_count(0, 2), 0)
        self.assertEqual(empty.indexes[0].distinct, 0)

    def test_add_remove(self):
        pair = analyse(self.a, self.b)
        self.assertEqual(pair.passages, self.report.passages[:2])
        self.assertTrue(pair.discovery.at(2).row(("cats", "chase")).universal)
        self.assertTrue(self.report.discovery.at(2).row(("cats", "chase")).partial)

    def test_all_permutations(self):
        passages = self.a, self.b, self.c
        for order in permutations(range(3)):
            s = analyse(*(passages[i] for i in order))
            self.assertEqual(s.passages, tuple(self.report.passages[i] for i in order))
            for i, j in combinations(range(3), 2):
                self.assertEqual(s.discovery.at(2).shared_count(i, j),
                                 self.report.discovery.at(2).shared_count(order[i], order[j]))

    def test_duplicates(self):
        s = analyse(self.a, self.b, self.a)
        self.assertIs(s.passages[0], s.passages[2])
        self.assertEqual(s.discovery.at(2).shared_count(0, 2), 2)
        self.assertEqual(s.discovery.at(2).row(("chase", "mice")).distinct_sources, 1)

    def test_window_is_independent(self):
        other = analyse(self.a, self.b, self.c, window_size=2)
        self.assertEqual(other.discovery, self.report.discovery)
        self.assertEqual(other.passages[0].vocabulary.wording.mattr.window_count, 2)
        self.assertEqual(self.report.passages[0].vocabulary.wording.mattr.window_count, 0)

    def test_discovery_settings_are_independent(self):
        other = analyse(self.a, self.b, self.c, discovery=DiscoveryConfig(3, 10))
        for old, new in zip(self.report.passages, other.passages, strict=True):
            self.assertEqual(old.grammar, new.grammar)
            self.assertEqual(old.phrases, new.phrases)
            self.assertEqual(old.vocabulary, new.vocabulary)
            self.assertEqual(old.discovery.at(3), new.discovery.at(3))

    def test_display_is_independent(self):
        d = self.report.discovery
        table = d.at(2)
        before = dict(table.masks)
        expected = table.row(("cats", "chase")).counts
        for sort in ("frequency", "relative", "coverage", "alphabetical"):
            row, = d.rows(PhraseQuery(sort=sort, condensed=True, limit=1))
            for unit in ("raw", 10, 25):
                row.values(unit)
        self.assertEqual(table.masks, before)
        self.assertEqual(table.row(("cats", "chase")).counts, expected)
        self.assertEqual(self.report, analyse(self.a, self.b, self.c))

    def test_unfiltered_intersections(self):
        d = analyse(self.a, self.a).discovery
        self.assertEqual(len(d.rows(PhraseQuery(condensed=True))), 1)
        self.assertEqual(d.at(2).shared_count(0, 1), 2)
        self.assertEqual(d.at(3).shared_count(0, 1), 1)

    def test_six_passages(self):
        d = analyse(self.a, self.b, self.c, self.c, self.b, self.a).discovery
        pairs = list(combinations(range(6), 2))
        self.assertEqual(len(pairs), 15)
        for i, j in pairs:
            table = d.at(2)
            self.assertEqual(table.shared_count(i, j), table.shared_count(j, i))
