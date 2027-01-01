"""Page and highlight complete written words in either orientation."""

from typing import Any
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.run import ProcessedRun
from analysis.similarity import calculate_similarity

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


def comparison(first, second):
    stats = calculate_run_statistics(ProcessedRun((first, second), (), (), None))
    return calculate_similarity(stats, check=True).pair(0, 1)


class TestEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = prepared("🙂 Red, red blue black green.")
        cls.b = prepared("BLUE red grey green green.")
        cls.v = comparison(cls.a, cls.b).wording

    def test_shared_order(self):
        self.assertEqual([r.term for r in self.v.evidence()], ["green", "red", "blue"])

    def test_exclusives(self):
        left, = self.v.evidence("first_only")
        right, = self.v.evidence("second_only")
        self.assertEqual((left.term, left.values()), ("black", (1, 0)))
        self.assertEqual((right.term, right.values()), ("grey", (0, 1)))
        self.assertEqual(left.second.spans, ())
        self.assertEqual(right.first.original_forms, ())

    def test_reverse(self):
        back = self.v.reversed()
        self.assertEqual(back.term("red").values(), (1, 2))
        self.assertEqual(back.evidence("first_only")[0].term, "grey")
        self.assertEqual(back.evidence("second_only")[0].term, "black")
        self.assertEqual(self.v.term("red").first, back.term("red").second)

    def test_original_positions(self):
        cell = self.v.term("red").first
        self.assertEqual(cell.word_indices, (0, 1))
        self.assertEqual([s.extract(self.a.original_text) for s in cell.spans], ["Red", "red"])
        self.assertEqual(dict(cell.original_forms), {"Red": 1, "red": 1})

    def test_rates(self):
        self.assertEqual(self.v.term("red").values(10), (4, 2))
        self.assertEqual(self.v.term("red").values(25), (10, 5))
        self.assertEqual(self.v.term("red").values(), (2, 1))

    def test_exclusions_and_denominators(self):
        a = prepared("red 43 https://example.org blue", numbers=("43",))
        b = prepared("red help@example.org green")
        v = comparison(a, b).wording
        self.assertEqual(v.jaccard.value, 1 / 3)
        self.assertEqual(v.term("red").values(10), (10 / 4, 10 / 3))
        self.assertEqual(v.term("blue").first.word_indices, (3,))

    def test_normalised_highlights(self):
        v = comparison(prepared("Colour color"), prepared("COLOR")).content
        self.assertEqual(v.term("color").values(), (2, 1))
        self.assertEqual(dict(v.term("color").first.original_forms), {"Colour": 1, "color": 1})

    def test_repeated_term_at_same_position(self):
        v = comparison(prepared("red-red"), prepared("red")).content
        self.assertEqual(v.term("red").first.word_indices, (0, 0))
        self.assertEqual(v.term("red").values(), (2, 1))
        self.assertEqual(v.jaccard.value, 1)

    def test_contraction_highlight(self):
        p = prepared("We don’t agree.")
        v = comparison(p, prepared("We do not agree.")).content
        self.assertEqual(v.term("not").first.spans[0].extract(p.original_text), "don’t")

    def test_missing_input(self):
        v = comparison(prepared("43", numbers=("43",)), prepared("green")).wording
        self.assertEqual(v.evidence(), ())
        self.assertEqual(v.evidence("second_only")[0].values(), (0, 1))
        self.assertEqual(v.term("green").first.rate(10), 0)
        self.assertIsNone(v.jaccard.value)

    def test_missing_term(self):
        with self.assertRaises(KeyError):
            self.v.term("absent")

    def test_pagination(self):
        self.assertEqual(self.v.evidence(limit=1) + self.v.evidence(offset=1), self.v.evidence())
        self.assertEqual(self.v.evidence(offset=10), ())

    def test_invalid_page(self):
        options: tuple[Any, ...] = ({"group": "bad"}, {"offset": -1}, {"limit": 0},
                                    {"offset": 0.5}, {"limit": True})
        for kwargs in options:
            with self.assertRaises(ValueError):
                self.v.evidence(**kwargs)

    def test_lazy_rows(self):
        with patch("analysis.similarity_evidence.term_evidence",
                   side_effect=AssertionError("created evidence")):
            v = comparison(self.a, self.b).wording
            self.assertEqual(v.shared_count, 3)
