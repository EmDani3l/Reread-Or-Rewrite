"""Summarise already accepted expressions. No new numerical recognition."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from unicodedata import category

from .occurrences import OccurrenceTable, occurrence_table
from .passage import ProcessedPassage, TextSpan

_FORMS = {"digits", "spelled_out", "mixed"}
_SPECIAL = {"date", "time", "fraction", "ratio", "range", "ambiguous", "mixed_range"}
_DASH = re.compile(r"[-‐‑–—]")
_JOIN = re.compile(r"\b(?:to|through|until|and)\b|[-‐‑–—]", re.IGNORECASE)
_MONTH = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b", re.I
)


@dataclass(frozen=True)
class NumericalStatistics:
    categories: OccurrenceTable
    representations: OccurrenceTable
    attributes: OccurrenceTable
    currency_symbols: OccurrenceTable
    date_styles: OccurrenceTable
    clock_styles: OccurrenceTable
    range_styles: OccurrenceTable
    connectors: OccurrenceTable
    numerical_word_indices: tuple[int, ...]

    @property
    def expression_count(self) -> int:
        return self.categories.total

    @property
    def numerical_word_count(self) -> int:
        return len(self.numerical_word_indices)


def _word_indices(p: ProcessedPassage) -> tuple[int, ...]:
    """Use exclusion spans so range connectors aren't counted as endpoint words."""
    spans = p.numerical_word_spans
    i = 0
    result = []
    for index, word in enumerate(p.words):
        while i < len(spans) and spans[i].end <= word.span.start:
            i += 1
        if i < len(spans) and spans[i].start < word.span.end:
            result.append(index)
    return tuple(result)


def _attributes(raw: str, form: str) -> Iterator[str]:
    if form == "digits":
        yield "decimal" if re.search(r"\d\.\d", raw) else "integer"
    elif form == "mixed" and re.search(r"\d\.\d", raw):
        yield "decimal"
    prefix = raw.lstrip("$£€¥ \t")
    if prefix.startswith(("-", "−")):
        yield "negative_sign"
    elif prefix.startswith("+"):
        yield "positive_sign"
    if re.search(r"\d,\d{3}(?!\d)", raw):
        yield "thousands_separator"
    if "%" in raw:
        yield "percentage"
    if form == "spelled_out":
        if _DASH.search(raw):
            yield "hyphenated_spelling"
        elif any(c.isspace() for c in raw):
            yield "spaced_spelling"
    if re.search(r"\band\b", raw, re.I):
        yield "contains_and"


def _clock(raw: str) -> str:
    if re.search(r"[ap]\s*\.?\s*m\.?(?!\w)", raw, re.I):
        return "am_pm"
    hour = re.match(r"(\d{1,2})[:.]", raw)
    if hour and (int(hour[1]) == 0 or int(hour[1]) > 12):
        return "24_hour"
    return "unspecified"


def _connector(
    text: str, span: TextSpan, excluded: tuple[TextSpan, ...]
) -> tuple[str, TextSpan] | None:
    """Prefer the gap between endpoint spans. Never count an endpoint sign as a dash."""
    endpoints = sorted(excluded, key=lambda s: s.start)
    if len(endpoints) >= 2:
        gaps = [(left.end, right.start) for left, right in zip(endpoints, endpoints[1:])]
    else:
        gaps = [(span.start, span.end)]
    choices = []
    for a, b in gaps:
        for m in _JOIN.finditer(text, a, b):
            key = m[0].casefold()
            if len(endpoints) < 2:
                if m.start() == span.start or m.end() == span.end:
                    continue
                if (key in "-‐‑" and text[m.start() - 1].isalpha()
                        and text[m.end()].isalpha()):
                    continue
            choices.append((key, TextSpan(*m.span())))
    if len(choices) == 1:
        return choices[0]
    return None


def calculate_numerical(p: ProcessedPassage) -> NumericalStatistics:
    """Numbers and special_numbers are projections of the same accepted hit list."""
    analysis = p.numerical_analysis
    mixed = {x.span for x in getattr(analysis, "mixed_numbers", ())}
    ranges = {x.span for x in getattr(analysis, "mixed_ranges", ())}
    # Some projections expose only the accepted expressions and their source kind.
    for item in getattr(analysis, "expressions", ()):
        kind = getattr(item, "kind", None)
        if kind in {"mixed", "mixed_number"}:
            mixed.add(item.span)
        elif kind == "mixed_range":
            ranges.add(item.span)
    categories: list[tuple[str, TextSpan]] = []
    forms = []
    attributes = []
    symbols = []
    dates = []
    clocks = []
    styles = []
    connectors = []

    for number in p.numbers:
        span = number.span
        form = "mixed" if span in mixed else number.form
        key = form if form in _FORMS else "unclassified"
        categories.append((key, span))
        if key in _FORMS:
            forms.append((key, span))
            raw = span.extract(p.original_text)
            attributes.extend((name, span) for name in _attributes(raw, key))

    for special in p.special_numbers:
        span = special.span
        raw = span.extract(p.original_text)
        kind = getattr(special, "kind", getattr(special, "category", "unclassified"))
        if span in ranges:
            kind = "mixed_range"
        elif kind == "ambiguous_separator":
            kind = "ambiguous"
        categories.append((kind if kind in _SPECIAL else "unclassified", span))
        if kind == "date":
            name = "written_month" if _MONTH.search(raw) else "numeric"
            dates.append((name, span))
        elif kind == "time":
            clocks.append((_clock(raw), span))
        elif kind in {"range", "mixed_range"}:
            connector = _connector(p.original_text, span, special.excluded_spans)
            if connector is None:
                styles.append(("unclassified", span))
            else:
                connectors.append(connector)
                styles.append(("dash" if _DASH.fullmatch(connector[0]) else "written", span))

    for _, span in categories:
        currency = False
        for i in range(span.start, span.end):
            ch = p.original_text[i]
            if category(ch) == "Sc":
                currency = True
                symbols.append((ch, TextSpan(i, i + 1)))
        if currency:
            attributes.append(("currency", span))

    n = p.word_count
    return NumericalStatistics(
        categories=occurrence_table(categories, n),
        representations=occurrence_table(forms, n),
        attributes=occurrence_table(attributes, n),
        currency_symbols=occurrence_table(symbols, n),
        date_styles=occurrence_table(dates, n),
        clock_styles=occurrence_table(clocks, n),
        range_styles=occurrence_table(styles, n),
        connectors=occurrence_table(connectors, n),
        numerical_word_indices=_word_indices(p),
    )
