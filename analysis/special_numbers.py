"""Recognition and validation of special numerical formats."""

import re
from collections.abc import Iterable, Iterator
from datetime import date, time
from typing import Literal

from .passage import SpecialNumberExpression, TextSpan
from .references import References, find_references


def spans_overlap(left: TextSpan, right: TextSpan) -> bool:
    """Return True when the two spans share at least one character."""
    return max(left.start, right.start) < min(left.end, right.end)


def overlaps_any(candidate: TextSpan, spans: Iterable[TextSpan]) -> bool:
    """Return True as soon as the candidate overlaps any supplied span."""
    return any(spans_overlap(candidate, span) for span in spans)


_MONTH_NAMES = (
    "january february march april may june july august "
    "september october november december"
).split()

_MONTHS = {name: i for i, name in enumerate(_MONTH_NAMES, start=1)}
_SHORT = {name[:3]: i for name, i in _MONTHS.items() if name != "may"}
_SHORT["sept"] = 9
_MONTHS.update(_SHORT)

_FULL_NAMES = "|".join(_MONTH_NAMES)
_SHORT_NAMES = "|".join(_SHORT)
_MONTH = rf"(?a:{_FULL_NAMES}|(?:{_SHORT_NAMES})(?:\.(?=[ \t]+[0-9]))?)"
_DAY = r"[0-9]{1,2}(?:st|nd|rd|th)?"

_DATE = re.compile(
    r"(?<!\w)(?<!\d[./-])(?:"
    r"(?P<numeric>[0-9]{1,4}(?P<sep>[./-])[0-9]{1,2}(?P=sep)[0-9]{1,4})"
    rf"|(?P<month_only>{_MONTH})[ \t]+(?P<month_year>[0-9]{{4}})"
    rf"|(?:(?P<day_first>{_DAY})[ \t]+(?P<month_after>{_MONTH})"
    rf"|(?P<month_first>{_MONTH})[ \t]+(?P<day_after>{_DAY}))"
    r"(?:,?[ \t]+(?P<year>[0-9]{4}))?"
    r")(?!\w|[./-]\d)",
    re.IGNORECASE,
)


def _valid_date(year: int, month: int, day: int) -> bool:
    """Check calendar rules, including leap years."""
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def _numeric_date_format(value: str, separator: str) -> str | None:
    first, middle, last = value.split(separator)
    a, b, c = int(first), int(middle), int(last)

    if len(first) == 4 and len(last) <= 2:
        return "numeric_year_first" if _valid_date(a, b, c) else None
    if len(last) != 4 or len(first) > 2:
        return None

    day_first = _valid_date(c, b, a)
    month_first = _valid_date(c, a, b)
    if day_first and month_first:
        return "numeric_ambiguous"
    if day_first:
        return "numeric_day_first"
    if month_first:
        return "numeric_month_first"
    return None


def _ordinal_suffix(day: int) -> str:
    if day in (11, 12, 13):
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


def _written_date_format(match: re.Match[str]) -> str | None:
    if match["month_only"]:
        return "written_month_year" if int(match["month_year"]) > 0 else None

    if match["day_first"]:
        day_text = match["day_first"]
        month_text = match["month_after"]
        style = "written_day_first"
    else:
        day_text = match["day_after"]
        month_text = match["month_first"]
        style = "written_month_first"

    if day_text.isdigit():
        day = int(day_text)
    else:
        day = int(day_text[:-2])
        if day_text[-2:].lower() != _ordinal_suffix(day):
            return None

    # A leap year allows 29 February when the writer omitted the year.
    year = int(match["year"] or "2000")
    month = _MONTHS[month_text.rstrip(".").lower()]
    return style if _valid_date(year, month, day) else None


def find_dates(
    text: str, refs: References | None = None
) -> tuple[SpecialNumberExpression, ...]:
    """Find dates in source order, skipping URLs and email addresses."""
    if refs is None:
        refs = find_references(text)
    protected = refs.urls + refs.emails
    dates: list[SpecialNumberExpression] = []

    for match in _DATE.finditer(text):
        span = TextSpan(*match.span())
        if overlaps_any(span, protected):
            continue

        if match["numeric"]:
            style = _numeric_date_format(match["numeric"], match["sep"])
        else:
            style = _written_date_format(match)

        if style is not None:
            dates.append(SpecialNumberExpression(span, "date", style, (span,)))

    return tuple(dates)


_TIME = re.compile(
    r"(?<!\w)(?<![0-9][.:/])"
    r"(?:"
    r"(?P<compact>[0-9]{4})[ \t]*hrs"
    r"|(?P<hour>[0-9]{1,2})"
    r"(?::(?P<minute>[0-9]{2})(?::(?P<second>[0-9]{2}))?)?"
    r"(?:[ \t]*(?P<marker>[ap](?:m|\.m\.?)|hrs))?"
    r")"
    r"(?!\w|[:.][0-9])",
    re.IGNORECASE,
)


def _time_format(match: re.Match[str]) -> str | None:
    """Validate a clock candidate and describe the convention it uses."""
    compact = match["compact"]
    marker = (match["marker"] or "").lower()

    if compact:
        hour = int(compact[:2])
        minute = int(compact[2:])
        second = 0
    else:
        # A bare integer or a duration such as '3 hrs' is not a clock time.
        if not match["minute"] and marker in ("", "hrs"):
            return None
        hour = int(match["hour"])
        minute = int(match["minute"] or 0)
        second = int(match["second"] or 0)

    try:
        time(hour, minute, second)
    except ValueError:
        return None

    if compact:
        return "compact_24_hour"
    if marker == "hrs":
        return "twenty_four_hour"
    if marker:
        return "twelve_hour" if 1 <= hour <= 12 else None
    if hour == 0 or hour > 12:
        return "twenty_four_hour"
    if match["second"]:
        return "clock_unspecified"
    return "time_or_ratio"


def find_times(
    text: str, refs: References | None = None
) -> tuple[SpecialNumberExpression, ...]:
    """Find clock times and ambiguous clock-like pairs in source order."""
    if refs is None:
        refs = find_references(text)
    protected = refs.urls + refs.emails
    results: list[SpecialNumberExpression] = []

    for match in _TIME.finditer(text):
        style = _time_format(match)
        if style is None:
            continue

        span = TextSpan(*match.span())
        if overlaps_any(span, protected):
            continue

        kind: Literal["time", "ambiguous"] = "ambiguous" if style == "time_or_ratio" else "time"
        results.append(SpecialNumberExpression(span, kind, style, (span,)))

    return tuple(results)


_FRACTION_GLYPHS = "¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞"

_FRACTION_OR_RATIO = re.compile(
    r"(?<!\w)(?<![0-9][.,:/⁄])"
    r"(?:"
    r"(?P<chain>[0-9]+(?:[ \t]*[:/⁄][ \t]*[0-9]+){2,})"
    rf"|(?P<glyph>(?:[0-9]+[ \t]*)?[{_FRACTION_GLYPHS}])"
    r"|(?P<left>[0-9]+)[ \t]*:[ \t]*(?P<right>[0-9]+)"
    r"|(?:(?P<whole>[0-9]+)[ \t]+)?"
    r"(?P<top>[0-9]+)[ \t]*(?P<slash>[/⁄])[ \t]*(?P<bottom>[0-9]+)"
    r")"
    r"(?!\w|[.,][0-9]|[ \t]*[:/⁄][ \t]*[0-9])"
)

_CLOCK_MARKER = re.compile(r"[ \t]*(?:[ap]\.?m|hrs)\b", re.IGNORECASE)


def _classify_pair(text: str, match: re.Match[str]) -> SpecialNumberExpression | None:
    """Classify a candidate after higher-priority matches have been removed."""
    span = TextSpan(*match.span())

    if match["glyph"]:
        style = "unicode" if len(match["glyph"]) == 1 else "mixed_unicode"
        return SpecialNumberExpression(span, "fraction", style, (span,))

    if match["left"]:
        if _CLOCK_MARKER.match(text, span.end):
            return None
        if not (match["left"] + match["right"]).strip("0"):
            return None
        return SpecialNumberExpression(span, "ratio", "colon", (span,))

    top, bottom = match["top"], match["bottom"]
    if not bottom.strip("0"):
        return None

    style = "slash"
    if match["whole"]:
        style = "mixed_slash"
    elif match["slash"] == "⁄":
        style = "fraction_slash"
    elif len(top) == len(bottom) == 2 and match[0] == f"{top}/{bottom}":
        a, b = int(top), int(bottom)
        if _valid_date(2000, a, b) or _valid_date(2000, b, a):
            return SpecialNumberExpression(span, "ambiguous", "fraction_or_date", (span,))

    return SpecialNumberExpression(span, "fraction", style, (span,))


def _unprotected_gaps(
    text: str, protected: Iterable[TextSpan]
) -> Iterator[tuple[int, int]]:
    """Yield the start and end of each gap in original character positions."""
    cursor = 0
    for span in sorted(protected, key=lambda s: s.start):
        if cursor < span.start:
            yield cursor, span.start
        cursor = max(cursor, span.end)
    if cursor < len(text):
        yield cursor, len(text)


def find_fractions_and_ratios(
    text: str, refs: References | None = None
) -> tuple[SpecialNumberExpression, ...]:
    """Return only new matches. Existing dates and clock candidates take priority."""
    if refs is None:
        refs = find_references(text)

    earlier = find_dates(text, refs) + find_times(text, refs)
    protected = refs.urls + refs.emails + tuple(item.span for item in earlier)
    results: list[SpecialNumberExpression] = []

    for start, end in _unprotected_gaps(text, protected):
        for match in _FRACTION_OR_RATIO.finditer(text, start, end):
            if match["chain"]:
                continue
            item = _classify_pair(text, match)
            if item is not None:
                results.append(item)

    return tuple(results)