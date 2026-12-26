"""Hand-labelled special numbers and character boundary checks."""

from unittest import TestCase

from analysis.passage import ProcessedPassage, SpecialNumberExpression, TextSpan
from analysis.special_numbers import overlaps_any, spans_overlap


class TestSpecialNumberExpression(TestCase):
    def test_passage_defaults_to_no_special_numbers(self):
        passage = ProcessedPassage(original_text="", words=())
        self.assertEqual(passage.special_numbers, ())

    def test_date_is_stored_separately(self):
        text = "On 25/12/2026."
        span = TextSpan(3, 13)
        date = SpecialNumberExpression(span, "date", "numeric_day_first", (span,))
        passage = ProcessedPassage(original_text=text, words=(), special_numbers=(date,))
        self.assertEqual(passage.numbers, ())
        self.assertEqual(passage.special_numbers[0].span.extract(text), "25/12/2026")
        self.assertTrue(overlaps_any(TextSpan(6, 8), date.excluded_spans))

    def test_range_preserves_connectors(self):
        text = "between 10 and 20"
        item = SpecialNumberExpression(
            span=TextSpan(0, 17),
            kind="range",
            format_type="between_and",
            excluded_spans=(TextSpan(8, 10), TextSpan(15, 17)),
        )
        self.assertEqual(item.span.extract(text), text)
        self.assertEqual([s.extract(text) for s in item.excluded_spans], ["10", "20"])
        for word in (TextSpan(0, 7), TextSpan(11, 14)):
            self.assertTrue(spans_overlap(word, item.span))
            self.assertFalse(overlaps_any(word, item.excluded_spans))

    def test_invalid_expression_span(self):
        for span in (TextSpan(-1, 3), TextSpan(2, 2), TextSpan(4, 2)):
            with self.subTest(span=span), self.assertRaises(ValueError):
                SpecialNumberExpression(span, "time", "clock", (span,))

    def test_invalid_exclusions(self):
        for excluded in (
            (),
            (TextSpan(2, 2),),
            (TextSpan(0, 3),),
            (TextSpan(4, 9),),
            (TextSpan(2, 5), TextSpan(4, 6)),
            (TextSpan(5, 7), TextSpan(2, 4)),
        ):
            with self.subTest(excluded=excluded), self.assertRaises(ValueError):
                SpecialNumberExpression(TextSpan(1, 8), "range", "dash", excluded)


class TestSpanOverlap(TestCase):
    def test_partial_overlap_in_both_directions(self):
        left, right = TextSpan(1, 5), TextSpan(3, 7)
        self.assertTrue(spans_overlap(left, right))
        self.assertTrue(spans_overlap(right, left))

    def test_containment_and_identical_spans(self):
        outer, inner = TextSpan(0, 10), TextSpan(3, 5)
        self.assertTrue(spans_overlap(outer, inner))
        self.assertTrue(spans_overlap(inner, outer))
        self.assertTrue(spans_overlap(outer, outer))

    def test_touching_and_separated_spans(self):
        self.assertFalse(spans_overlap(TextSpan(0, 3), TextSpan(3, 6)))
        self.assertFalse(spans_overlap(TextSpan(0, 3), TextSpan(5, 8)))

    def test_empty_collection(self):
        self.assertFalse(overlaps_any(TextSpan(2, 4), ()))

    def test_overlap_with_second_protected_span(self):
        protected = (TextSpan(0, 3), TextSpan(8, 15))
        self.assertTrue(overlaps_any(TextSpan(10, 12), protected))
        self.assertFalse(overlaps_any(TextSpan(3, 8), protected))