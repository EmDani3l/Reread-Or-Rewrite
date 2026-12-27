"""Recognise digit expressions and English cardinal number components."""

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from .normalisation import normalise_word
from .passage import NumberExpression, TextSpan
from .words import CURRENCY_PREFIX, extract_word_spans


_INTEGER = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_DIGITS = re.compile(
    rf"[+-]?(?P<currency>{CURRENCY_PREFIX})?"
    rf"{_INTEGER}(?P<decimal>\.\d+)?"
    r"(?P<percent>%)?"
)


def classify_digit_expression(text: str, span: TextSpan) -> NumberExpression | None:
    """Classify one complete written word, keeping its original position."""
    match = _DIGITS.fullmatch(span.extract(text))
    if match is None:
        return None

    if match["currency"]:
        if match["percent"]:
            return None
        return NumberExpression(span, "digits", kind="currency")
    if match["percent"]:
        return NumberExpression(span, "digits", kind="percentage")
    if match["decimal"]:
        return NumberExpression(span, "digits", kind="decimal")
    return NumberExpression(span, "digits", kind="integer")

def parse_digit_parts(
    text: str,
    span: TextSpan,
) -> tuple[Decimal, str | None, bool] | None:
    """Return the signed value, currency and percentage flag of one valid number."""

    number = classify_digit_expression(text, span)

    if number is None:
        return None

    raw = span.extract(text)

    match = re.search(CURRENCY_PREFIX, raw)
    currency = match.group() if match else None

    if currency is not None:
        raw = raw.replace(currency, "", 1)

    value = Decimal(raw.replace(",", "").removesuffix("%"))

    return value, currency, number.kind == "percentage"

def find_digit_expressions(text: str) -> tuple[NumberExpression, ...]:
    """Collect digit expressions in order, including repeated occurrences."""
    numbers = []
    for span in extract_word_spans(text):
        number = classify_digit_expression(text, span)
        if number is not None:
            numbers.append(number)
    return tuple(numbers)


@dataclass(frozen=True)
class _NumberPart:
    """One candidate component of an English cardinal number."""

    category: Literal[
        "zero", "unit", "teen", "tens", "compound",
        "hundred", "scale", "connector", "article",
    ]
    value: int | None = None


_UNITS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9,
}

_TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}

_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_SCALES = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}


def _classify_number_part(word: str) -> _NumberPart | None:
    """Classify one written word before grouping neighbouring words."""
    word = normalise_word(word)

    if word == "zero":
        return _NumberPart("zero", 0)
    if word in _UNITS:
        return _NumberPart("unit", _UNITS[word])
    if word in _TEENS:
        return _NumberPart("teen", _TEENS[word])
    if word in _TENS:
        return _NumberPart("tens", _TENS[word])
    if word == "hundred":
        return _NumberPart("hundred", 100)
    if word in _SCALES:
        return _NumberPart("scale", _SCALES[word])
    if word == "and":
        return _NumberPart("connector")
    if word == "a":
        return _NumberPart("article")

    tens, separator, unit = word.partition("-")
    if separator and tens in _TENS and unit in _UNITS:
        return _NumberPart("compound", _TENS[tens] + _UNITS[unit])

    return None


@dataclass(frozen=True)
class _CandidateGroup:
    """Adjacent number parts that the parser may examine together."""

    start: int  # Index in the original tuple of written word spans.
    parts: tuple[_NumberPart, ...]


def _can_join(text: str, left: TextSpan, right: TextSpan) -> bool:
    """Allow one or more spaces or tabs between consecutive words."""
    gap = text[left.end:right.start]
    return bool(gap) and all(char in " \t" for char in gap)


def _prepare_number_groups(
    text: str,
    spans: tuple[TextSpan, ...],
) -> tuple[_CandidateGroup, ...]:
    """Classify each word once and keep the original word indices."""
    groups: list[_CandidateGroup] = []
    parts: list[_NumberPart] = []
    start = 0

    for index, span in enumerate(spans):
        part = _classify_number_part(span.extract(text))

        if parts and (part is None or not _can_join(text, spans[index - 1], span)):
            groups.append(_CandidateGroup(start, tuple(parts)))
            parts.clear()

        if part is not None:
            if not parts:
                start = index
            parts.append(part)

    if parts:
        groups.append(_CandidateGroup(start, tuple(parts)))

    return tuple(groups)


def _parse_below_100(parts: tuple[_NumberPart, ...], start: int) -> int | None:
    """Return the exclusive end index of one number from zero to ninety-nine."""
    if not 0 <= start < len(parts):
        return None

    category = parts[start].category
    if category not in ("zero", "unit", "teen", "tens", "compound"):
        return None

    end = start + 1
    if category == "tens" and end < len(parts) and parts[end].category == "unit":
        return end + 1

    return end


def _starts_hundreds(parts: tuple[_NumberPart, ...], start: int) -> bool:
    """Check for a unit or article immediately followed by 'hundred'."""
    return (
        0 <= start < len(parts) - 1
        and parts[start].category in ("unit", "article")
        and parts[start + 1].category == "hundred"
    )


def _parse_below_1000(parts: tuple[_NumberPart, ...], start: int) -> int | None:
    """Return the exclusive end of one cardinal number below 1,000."""
    if not _starts_hundreds(parts, start):
        return _parse_below_100(parts, start)

    # The multiplier and 'hundred' already form a complete number.
    end = start + 2
    remainder = end
    if remainder < len(parts) and parts[remainder].category == "connector":
        remainder += 1

    # Leave 'and' outside the number unless a valid remainder follows.
    if remainder >= len(parts) or parts[remainder].category == "zero":
        return end

    # In 'one hundred and five hundred', keep 'five' with its own 'hundred'.
    if _starts_hundreds(parts, remainder):
        return end

    remainder_end = _parse_below_100(parts, remainder)
    return end if remainder_end is None else remainder_end


def _extend_after_scale(parts: tuple[_NumberPart, ...], end: int) -> int:
    """Optionally include 'and' followed by a final number from 1 to 99."""
    if end >= len(parts) or parts[end].category != "connector":
        return end

    start = end + 1
    if start >= len(parts) or parts[start].category == "zero":
        return end

    tail_end = _parse_below_100(parts, start)
    if tail_end is None:
        return end

    # Keep 'two' with 'two hundred' or 'two thousand' in a separate expression.
    if tail_end < len(parts) and parts[tail_end].category in ("hundred", "scale"):
        return end

    return tail_end


def _parse_cardinal(parts: tuple[_NumberPart, ...], start: int) -> int | None:
    """Return the exclusive end of one English cardinal number up to billions."""
    if not 0 <= start < len(parts):
        return None
    if parts[start].category == "zero":
        return start + 1

    end = start
    previous_scale: int | None = None

    while end < len(parts) and parts[end].category != "zero":
        # 'A million' uses 'a' directly. 'A hundred million' uses the hundreds parser.
        if (
            parts[end].category == "article"
            and end + 1 < len(parts)
            and parts[end + 1].category == "scale"
        ):
            group_end = end + 1
        else:
            group_end = _parse_below_1000(parts, end)

        if group_end is None:
            break

        # A group without a scale is the final group.
        if group_end == len(parts) or parts[group_end].category != "scale":
            return group_end

        scale = parts[group_end].value
        if scale is None or (previous_scale is not None and scale >= previous_scale):
            break

        # Only commit to this group once its scale has been accepted.
        previous_scale = scale
        end = group_end + 1

    if end == start:
        return None
    return _extend_after_scale(parts, end)


def _is_no_one(
    text: str,
    spans: tuple[TextSpan, ...],
    first: int,
    stop: int,
) -> bool:
    """Exclude standalone 'one' immediately following 'no' across spaces or tabs."""
    if first == 0 or stop != first + 1:
        return False

    previous = spans[first - 1]
    current = spans[first]
    return (
        normalise_word(current.extract(text)) == "one"
        and _can_join(text, previous, current)
        and normalise_word(previous.extract(text)) == "no"
    )


def find_spelled_out_expressions(text: str) -> tuple[NumberExpression, ...]:
    """Find English cardinal numbers in source order, preserving repetitions."""
    spans = extract_word_spans(text)
    numbers: list[NumberExpression] = []

    for group in _prepare_number_groups(text, spans):
        index = 0
        while index < len(group.parts):
            end = _parse_cardinal(group.parts, index)
            if end is None:
                index += 1
                continue

            # Convert group-relative positions to passage-wide word indices.
            first = group.start + index
            stop = group.start + end

            if not _is_no_one(text, spans, first, stop):
                span = TextSpan(spans[first].start, spans[stop - 1].end)
                numbers.append(NumberExpression(span, "spelled_out", kind="integer"))

            index = end

    return tuple(numbers)


def parse_cardinal_value(text: str) -> int | None:
    """Evaluate one complete English cardinal accepted by the existing scanner."""

    matches = find_spelled_out_expressions(text)

    # Require exactly one expression covering the complete input.
    if len(matches) != 1 or matches[0].span != TextSpan(0, len(text)):
        return None

    total = 0
    chunk = 0

    for word in extract_word_spans(text):
        part = _classify_number_part(word.extract(text))

        if part is None:
            return None

        if part.category == "connector":
            continue

        if part.category == "article":
            chunk = 1

        elif part.value is None:
            return None

        elif part.category == "hundred":
            chunk *= 100

        elif part.category == "scale":
            total += chunk * part.value
            chunk = 0

        else:
            chunk += part.value

    return total + chunk