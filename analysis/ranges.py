"""Digit endpoints for numerical ranges."""

import re
from dataclasses import dataclass
from decimal import Decimal

from .numbers import classify_digit_expression
from .passage import TextSpan
from .words import CURRENCY_PREFIX


@dataclass(frozen=True)
class DigitEndpoint:
    """One digit-based endpoint of a potential numerical range."""

    span: TextSpan
    value: Decimal
    currency: str | None = None
    is_percentage: bool = False


def parse_digit_endpoint(
    text: str,
    span: TextSpan,
) -> DigitEndpoint | None:
    """Parse one complete candidate, preserving its position and written scale."""

    number = classify_digit_expression(text, span)

    if number is None:
        return None

    raw = span.extract(text)

    match = re.search(CURRENCY_PREFIX, raw)
    currency = match.group() if match else None

    if currency is not None:
        raw = raw.replace(currency, "", 1)

    value = Decimal(raw.replace(",", "").removesuffix("%"))

    return DigitEndpoint(
        span,
        value,
        currency,
        number.kind == "percentage",
    )


def compatible_digit_units(
    left: DigitEndpoint,
    right: DigitEndpoint,
) -> bool:
    """Check whether two endpoints can share a currency or percent sign."""

    if left.currency is not None or right.currency is not None:
        if left.is_percentage or right.is_percentage:
            return False

        return right.currency is None or left.currency == right.currency

    return not left.is_percentage or right.is_percentage