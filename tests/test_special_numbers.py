"""Hand-labelled special numbers and character boundary checks."""

from unittest import TestCase

from analysis.passage import ProcessedPassage, SpecialNumberExpression, TextSpan
from analysis.special_numbers import find_dates, find_times, overlaps_any, spans_overlap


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


class TestDates(TestCase):
    def check_date(self, text: str, style: str) -> None:
        span = TextSpan(0, len(text))
        expected = SpecialNumberExpression(span, "date", style, (span,))
        self.assertEqual(find_dates(text), (expected,), text)

    def test_numeric_formats(self):
        self.check_date("25/12/2026", "numeric_day_first")
        self.check_date("12-25-2026", "numeric_month_first")
        self.check_date("2026-12-25", "numeric_year_first")
        self.check_date("25.12.2026", "numeric_day_first")

    def test_ambiguous_order(self):
        self.check_date("03/04/2026", "numeric_ambiguous")

    def test_leap_years(self):
        self.check_date("29/02/2024", "numeric_day_first")
        self.check_date("2000-02-29", "numeric_year_first")
        for text in ("29/02/2025", "1900-02-29", "February 29, 2023"):
            self.assertEqual(find_dates(text), (), text)

    def test_invalid_dates(self):
        for text in ("31/04/2026", "13/14/2026", "00/12/2026", "2026-13-01",
                     "31 April 2026", "February 30", "January 0000"):
            self.assertEqual(find_dates(text), (), text)

    def test_written_months(self):
        self.check_date("25 December 2026", "written_day_first")
        self.check_date("December 25, 2026", "written_month_first")
        self.check_date("25 Dec. 2026", "written_day_first")
        self.check_date("Sept. 3, 2026", "written_month_first")

    def test_partial_dates(self):
        self.check_date("29 February", "written_day_first")
        self.check_date("March 15", "written_month_first")
        self.check_date("December 2026", "written_month_year")

    def test_ordinals(self):
        for day in ("1st", "2nd", "3rd", "11th", "12th", "13th", "21st", "31st"):
            self.check_date(f"{day} January 2026", "written_day_first")
        self.check_date("December 25th, 2026", "written_month_first")
        for day in ("1th", "11st", "12nd", "13rd", "22th"):
            self.assertEqual(find_dates(f"{day} January 2026"), (), day)

    def test_unsupported_or_incomplete_formats(self):
        for text in ("25/12", "25/12/26", "25/12-2026", "2026", "December",
                     "May I go?", "v1.2.3", "25\nDecember", "ID2026-12-25"):
            self.assertEqual(find_dates(text), (), text)

    def test_preserve_original_text_and_order(self):
        text = "On 25TH\tDEC 2026, then 03/04/2027."
        dates = find_dates(text)
        self.assertEqual([d.span.extract(text) for d in dates],
                         ["25TH\tDEC 2026", "03/04/2027"])

    def test_repeated_dates_have_distinct_positions(self):
        dates = find_dates("2026-12-25, 2026-12-25.")
        self.assertEqual([d.span for d in dates], [TextSpan(0, 10), TextSpan(12, 22)])

    def test_references_are_protected(self):
        text = "Visit https://example.org/2026-12-25 or 25.12.2026@example.com on 25 Dec."
        self.assertEqual([d.span.extract(text) for d in find_dates(text)], ["25 Dec"])

    def test_sentence_period_after_full_month(self):
        text = "We met on 25 December. 2026 was busy."
        self.assertEqual([d.span.extract(text) for d in find_dates(text)], ["25 December"])


class TestTimes(TestCase):
    def check_time(self, text: str, style: str) -> None:
        span = TextSpan(0, len(text))
        expected = SpecialNumberExpression(span, "time", style, (span,))
        self.assertEqual(find_times(text), (expected,), text)

    def test_am_pm_variations(self):
        for text in ("3pm", "3 PM", "3:30pm", "03:30 AM", "9\tAm", "7:15 pM"):
            self.check_time(text, "twelve_hour")

    def test_dotted_markers(self):
        for text in ("3 p.m.", "9:30 A.M.", "7a.m.", "11:45 p.m"):
            self.check_time(text, "twelve_hour")

    def test_midnight_and_noon(self):
        self.check_time("12:00 am", "twelve_hour")
        self.check_time("12 PM", "twelve_hour")
        self.check_time("00:00", "twenty_four_hour")

    def test_twenty_four_hour_times(self):
        for text in ("13:00", "15:30", "23:59", "09:30 hrs"):
            self.check_time(text, "twenty_four_hour")

    def test_seconds(self):
        self.check_time("23:59:59", "twenty_four_hour")
        self.check_time("3:04:05 pm", "twelve_hour")
        self.check_time("09:15:00", "clock_unspecified")

    def test_compact_times_require_hrs(self):
        for text in ("1530 hrs", "0900hrs", "0000 HRS"):
            self.check_time(text, "compact_24_hour")
        for text in ("1530", "2026", "3 hrs", "12hrs"):
            self.assertEqual(find_times(text), (), text)

    def test_ambiguous_pairs(self):
        for text in ("3:30", "09:30", "10:20", "12:00"):
            span = TextSpan(0, len(text))
            expected = SpecialNumberExpression(span, "ambiguous", "time_or_ratio", (span,))
            self.assertEqual(find_times(text), (expected,), text)

    def test_invalid_clock_values(self):
        for text in ("24:00", "25:30", "12:60", "12:30:60", "2460 hrs", "2360hrs"):
            self.assertEqual(find_times(text), (), text)

    def test_invalid_twelve_hour_values(self):
        for text in ("0am", "00:30 AM", "13pm", "15:30 p.m.", "23:59:59 PM"):
            self.assertEqual(find_times(text), (), text)

    def test_no_partial_matches(self):
        for text in ("3:2", "16:9", "1:100", "123:45", "3:7 pm", "ID3pm",
                     "3pmish", "3.30 pm", "12:30:45:00", "3\npm"):
            self.assertEqual(find_times(text), (), text)

    def test_punctuation_and_original_spelling(self):
        text = "At 3:30 p.m., then 7PM. We left at 23:00."
        self.assertEqual([t.span.extract(text) for t in find_times(text)],
                         ["3:30 p.m.", "7PM", "23:00"])

    def test_repeated_times_keep_distinct_offsets(self):
        times = find_times("3pm, 3pm.")
        self.assertEqual([t.span for t in times], [TextSpan(0, 3), TextSpan(5, 8)])

    def test_references_are_protected(self):
        text = "Visit https://example.org/15:30 or email 3pm@example.org at 6pm."
        self.assertEqual([t.span.extract(text) for t in find_times(text)], ["6pm"])