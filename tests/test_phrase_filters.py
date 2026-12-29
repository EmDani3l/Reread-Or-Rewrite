"""Selections affect presentation only, including after condensation."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.phrase_filters import PhraseQuery
from analysis.run import ProcessedRun

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def compare(*texts):
    items = tuple(prepared(t) for t in texts)
    return calculate_run_statistics(ProcessedRun(items, (), (), None)).discovery


def keys(d, **kwargs):
    return [" ".join(r.key) for r in d.rows(PhraseQuery(**kwargs))]


class TestPhraseFilters(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = compare("green tea. green tea. hot tea. hot tea. ice cream.",
                        "green tea. ice cream. red wine.", "green tea. iced water.")

    def test_default(self):
        self.assertEqual(keys(self.d), ["green tea", "ice cream"])

    def test_repeated(self):
        self.assertEqual(keys(self.d, kind="repeated", passage=0), ["green tea", "hot tea"])
        self.assertEqual(keys(self.d, kind="repeated", passage=1), [])

    def test_kinds(self):
        self.assertEqual(keys(self.d, kind="partial"), ["ice cream"])
        self.assertEqual(keys(self.d, kind="universal"), ["green tea"])
        self.assertEqual(keys(self.d, kind="exclusive_repeated"), ["hot tea"])
        self.assertEqual(keys(self.d, kind="singleton"), ["iced water", "red wine"])
        self.assertEqual(keys(self.d, kind="exclusive", passage=1), ["red wine"])

    def test_local_and_combined(self):
        self.assertEqual(keys(self.d, min_count=2), ["green tea"])
        self.assertEqual(keys(self.d, min_count=2, passage=1), [])
        self.assertEqual(keys(self.d, min_total=4, passage=1), ["green tea"])
        self.assertEqual(keys(self.d, min_total=5), [])

    def test_minimum_coverage(self):
        self.assertEqual(keys(self.d, kind="all", min_passages=3), ["green tea"])
        self.assertEqual(keys(self.d, min_passages=4), [])

    def test_content_filters(self):
        d = compare(*["in the. green tea. in town."] * 2)
        self.assertEqual(keys(d, min_content=1), ["green tea", "in town"])
        self.assertEqual(keys(d, min_content=2), ["green tea"])
        self.assertEqual(keys(d, content_edges=True), ["green tea"])
        self.assertIn("in the", keys(d))

    def test_one_content_word_per_compound(self):
        d = compare(*["well-known and"] * 2)
        self.assertEqual(keys(d, min_content=2), [])

    def test_contextual_content_keeps_raw_counts(self):
        p = prepared("green tea. green tea.")
        words = tuple(replace(w, content_terms=()) if i < 2 else w for i, w in enumerate(p.words))
        run = ProcessedRun((replace(p, words=words),), (), (), None)
        d = calculate_run_statistics(run).discovery
        row, = d.rows(PhraseQuery(kind="repeated", min_content=2))
        self.assertEqual(row.cells[0].content_counts, (0, 2))
        self.assertEqual(row.counts, (2,))

    def test_nested(self):
        d = compare(*["the old red barn"] * 2)
        self.assertEqual(len(keys(d)), 6)
        self.assertEqual(keys(d, condensed=True), ["the old red barn"])
        self.assertEqual(d.at(2).shared, 3)
        self.assertEqual(len(keys(d, n=2, condensed=True)), 3)

    def test_independent_shorter_occurrence(self):
        d = compare("the old red barn. old red.", "the old red barn.")
        self.assertEqual(keys(d, condensed=True), ["the old red barn", "old red"])

    def test_singleton_cannot_hide_repetition(self):
        d = compare("new red barn. old red barn.", "another day")
        self.assertIn("red barn", keys(d, kind="all", condensed=True))

    def test_overlap_condensation(self):
        d = compare("go go go go", "go go go go")
        self.assertEqual(keys(d, condensed=True), ["go go go go"])
        self.assertEqual(d.at(2).row(("go", "go")).counts, (3, 3))

    def test_sort_orders(self):
        d = compare("red tea. red tea. green tea today.", "red tea. green tea today.")
        self.assertEqual(keys(d, sort="longest")[0], "green tea today")
        self.assertEqual(keys(d, sort="coverage")[0], "green tea today")
        self.assertEqual(keys(d, sort="combined")[0], "red tea")
        self.assertEqual(keys(d, sort="frequency")[0], "red tea")
        self.assertEqual(keys(d, sort="alphabetical")[0], "green tea")

    def test_relative_sort(self):
        d = compare("red tea. red tea. wait here. wait there.", "green tea")
        self.assertEqual(keys(d, kind="all", sort="frequency")[0], "red tea")
        self.assertEqual(keys(d, kind="all", sort="relative")[0], "green tea")

    def test_view(self):
        d = compare("colour chart", "color chart")
        self.assertEqual(keys(d), [])
        self.assertEqual(keys(d, view="normalised"), ["color chart"])

    def test_pagination(self):
        first = keys(self.d, kind="all", limit=2)
        rest = keys(self.d, kind="all", offset=2)
        self.assertEqual(first + rest, keys(self.d, kind="all"))
        self.assertEqual(keys(self.d, offset=100), [])

    def test_no_reparse_or_reindex(self):
        with patch("analysis.descriptive.prepare_words", side_effect=AssertionError), \
                patch("analysis.descriptive.discover_passage", side_effect=AssertionError):
            self.assertEqual(keys(self.d, min_content=2, condensed=True), ["green tea", "ice cream"])

    def test_invalid_queries(self):
        for kwargs in ({"kind": "unknown"}, {"view": "other"}, {"passage": -1}, {"passage": 3},
                       {"limit": 0}, {"min_count": True}, {"min_total": 0}, {"min_passages": 0},
                       {"min_content": -1}, {"content_edges": 1}, {"condensed": None},
                       {"n": 1}, {"n": 7}, {"offset": -2}, {"sort": "random"}):
            with self.subTest(options=kwargs), self.assertRaises(ValueError):
                keys(self.d, **kwargs)
