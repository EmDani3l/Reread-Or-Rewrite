"""Use accepted spans as fixtures. Recognition itself belongs to Phase 3."""

from unittest import TestCase
from unittest.mock import Mock

from analysis.numerical_statistics import calculate_numerical
from analysis.passage import NumberExpression, ProcessedPassage, TextSpan, WrittenWord
from analysis.words import extract_word_spans


def summarise(*items: tuple[str, str]):
    text = " | ".join(raw for _, raw in items)
    words = tuple(WrittenWord(s, None, ()) for s in extract_word_spans(text))
    numbers = []
    specials = []
    mixed = []
    ranges = []
    start = 0
    for kind, raw in items:
        span = TextSpan(start, start + len(raw))
        if kind == "digits":
            numbers.append(NumberExpression(span, "digits"))
        elif kind == "spelled_out":
            numbers.append(NumberExpression(span, "spelled_out"))
        elif kind == "mixed":
            number = Mock(span=span, form="mixed")
            numbers.append(number)
            mixed.append(number)
        else:
            parts = (span,)
            if kind in {"range", "mixed_range"}:
                for join in (" to ", "–", " through ", " until ", " and "):
                    if join in raw.lower():
                        i = start + raw.lower().index(join)
                        parts = (TextSpan(start, i), TextSpan(i + len(join), span.end))
                        break
            label = "range" if kind == "mixed_range" else kind
            special = Mock(span=span, kind=label, excluded_spans=parts)
            specials.append(special)
            if kind == "mixed_range":
                ranges.append(special)
        start = span.end + 3
    p = ProcessedPassage(
        text, words, numbers=tuple(numbers), special_numbers=tuple(specials),
        numerical_analysis=Mock(mixed_numbers=tuple(mixed), mixed_ranges=tuple(ranges),
                                expressions=tuple(numbers + specials)),
    )
    return calculate_numerical(p)


class TestNumericalStatistics(TestCase):
    def test_all_categories_once(self):
        samples = (
            ("digits", "43"), ("spelled_out", "nine"), ("mixed", "2 million"),
            ("date", "2025-12-24"), ("time", "13:45"), ("fraction", "3/4"),
            ("ratio", "3:2"), ("ambiguous", "1/2"), ("range", "3–7"),
            ("mixed_range", "3 to 5 million"),
        )
        n = summarise(*samples)
        self.assertEqual(n.expression_count, len(samples))
        self.assertEqual(dict(n.categories.counts), {kind: 1 for kind, _ in samples})
        self.assertEqual(n.representations.total, 3)
        self.assertEqual(n.representations.share("mixed"), 100/3)

    def test_no_independent_numbers(self):
        n = summarise(("range", "3–4"), ("time", "09:30"))
        self.assertIsNone(n.representations.share("digits"))
        self.assertEqual(n.attributes.count("integer"), 0)

    def test_distinct_words(self):
        n = summarise(("spelled_out", "one hundred and five"), ("range", "2 to 3"))
        self.assertEqual(n.numerical_word_indices, (0, 1, 2, 3, 4, 6))
        self.assertEqual(n.numerical_word_count, 6)
        self.assertEqual(n.expression_count, 2)

    def test_one_word_multiple_parts(self):
        span = TextSpan(0, 3)
        r = Mock(kind="range", span=span, excluded_spans=(TextSpan(0, 1), TextSpan(2, 3)))
        p = ProcessedPassage("1-2", (WrittenWord(span, None, ()),), special_numbers=(r,))
        n = calculate_numerical(p)
        self.assertEqual(n.numerical_word_indices, (0,))
        self.assertEqual(n.connectors.count("-"), 1)

    def test_overlapping_attributes(self):
        n = summarise(("digits", "-$1,200.50"), ("digits", "+20%"))
        self.assertEqual(n.expression_count, 2)
        for key in ("decimal", "integer", "negative_sign", "positive_sign", "currency",
                    "thousands_separator", "percentage"):
            self.assertEqual(n.attributes.count(key), 1)
            self.assertEqual(n.attributes.share(key, denominator=n.expression_count), 50)

    def test_currency_occurrences_vs_expressions(self):
        n = summarise(("range", "$3–$7"), ("digits", "£43"))
        self.assertEqual(n.attributes.count("currency"), 2)
        self.assertEqual(dict(n.currency_symbols.counts), {"$": 2, "£": 1})
        self.assertEqual(n.currency_symbols.spans("$"), (TextSpan(0, 1), TextSpan(3, 4)))

    def test_spelled_attributes(self):
        n = summarise(("spelled_out", "forty-three"), ("spelled_out", "forty three"),
                      ("spelled_out", "one hundred and six"), ("spelled_out", "seven"))
        self.assertEqual(n.attributes.count("hyphenated_spelling"), 1)
        self.assertEqual(n.attributes.count("spaced_spelling"), 2)
        self.assertEqual(n.attributes.count("contains_and"), 1)

    def test_mixed_decimal(self):
        n = summarise(("mixed", "2.5 million"))
        self.assertEqual(n.attributes.count("decimal"), 1)
        self.assertEqual(n.representations.share("mixed"), 100)

    def test_date_styles(self):
        n = summarise(("date", "2025-03-25"), ("date", "25 March 2025"),
                      ("date", "Apr. 1, 2025"))
        self.assertEqual(dict(n.date_styles.counts), {"numeric": 1, "written_month": 2})
        self.assertEqual(n.attributes.count("negative_sign"), 0)

    def test_clock_styles(self):
        n = summarise(("time", "9:30 p.m."), ("time", "8 AM"), ("time", "14:00"),
                      ("time", "00:15"), ("time", "09:30"), ("time", "12:00"))
        self.assertEqual(dict(n.clock_styles.counts), {"am_pm": 2, "24_hour": 2,
                                                      "unspecified": 2})

    def test_connector_positions(self):
        raw = "forty-three TO sixty-five"
        n = summarise(("range", raw))
        self.assertEqual(n.connectors.spans("to")[0].extract(raw), "TO")
        self.assertEqual(n.connectors.total, 1)

    def test_sign_is_not_a_connector(self):
        n = summarise(("range", "-5–-3"), ("range", "-4 to -1"))
        self.assertEqual(dict(n.connectors.counts), {"–": 1, "to": 1})
        self.assertEqual(n.range_styles.share("dash"), 50)

    def test_written_connectors(self):
        n = summarise(("range", "1 through 3"), ("range", "4 until 7"),
                      ("mixed_range", "2 and 5 million"))
        self.assertEqual(n.range_styles.count("written"), 3)
        self.assertEqual(n.attributes.count("contains_and"), 0)
        self.assertEqual(n.connectors.count("and"), 1)

    def test_endpoint_conjunction_is_not_the_connector(self):
        n = summarise(("range", "one hundred and two TO five hundred"))
        self.assertEqual(n.range_styles.count("written"), 1)
        self.assertEqual(n.connectors.count("to"), 1)

    def test_unclassified_format_preserves_category(self):
        n = summarise(("range", "1…2"))
        self.assertEqual(n.range_styles.count("unclassified"), 1)
        self.assertEqual(n.categories.count("range"), 1)
        self.assertEqual(n.connectors.total, 0)

    def test_range_projection_preserves_mixed_identity(self):
        span = TextSpan(0, 11)
        item = Mock(kind="mixed_range", span=span)
        source = Mock(spec=["expressions"], expressions=(item,))
        special = Mock(span=span, kind="range", excluded_spans=(span,))
        p = ProcessedPassage("2–5 million", (), special_numbers=(special,), numerical_analysis=source)
        n = calculate_numerical(p)
        self.assertEqual(n.categories.counts, (("mixed_range", 1),))
        self.assertEqual(n.range_styles.count("dash"), 1)

    def test_no_recognition_from_raw_text(self):
        p = ProcessedPassage("$123.00", (WrittenWord(TextSpan(0, 7), None, ()),))
        n = calculate_numerical(p)
        self.assertEqual(n.expression_count, 0)
        self.assertEqual(n.currency_symbols.total, 0)
        self.assertIsNone(n.representations.share("digits"))
