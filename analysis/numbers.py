"""Recognise digit expressions and English cardinal number components."""

import re
from dataclasses import dataclass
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