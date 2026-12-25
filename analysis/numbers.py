"""Recognise digit expressions in the original written word spans."""

import re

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