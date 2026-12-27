"""Building blocks for mixed numerical expressions."""

import re
from dataclasses import dataclass
from decimal import Decimal, localcontext

from .numbers import parse_digit_parts
from .passage import NumberExpression, TextSpan
from .words import CURRENCY_PREFIX


_SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}


def scale_multiplier(word: str) -> int | None:
    """Look up one complete scale word without changing the original text."""

    return _SCALES.get(word.casefold())


def _validate_span(span: TextSpan) -> None:
    """Check that a numerical span has valid starting and ending positions."""

    if span.start < 0 or span.end <= span.start:
        raise ValueError("A number must cover a non-empty span.")


@dataclass(frozen=True)
class NumberComponent:
    """One unsigned part of a number, such as '3 million' or a final '250'."""

    span: TextSpan
    coefficient: Decimal
    multiplier: int = 1

    def __post_init__(self) -> None:
        _validate_span(self.span)

        if not self.coefficient.is_finite() or self.coefficient < 0:
            raise ValueError(
                "A coefficient must be finite and non-negative."
            )

        if self.multiplier != 1 and self.multiplier not in _SCALES.values():
            raise ValueError("Unsupported numerical multiplier.")

    @property
    def value(self) -> Decimal:
        """Scale the coefficient without rounding long digit strings."""

        with localcontext() as context:
            digits = len(self.coefficient.as_tuple().digits)

            context.prec = max(
                context.prec,
                digits + len(str(self.multiplier)),
            )

            return self.coefficient * self.multiplier


@dataclass(frozen=True)
class MixedNumber:
    """A complete mixed expression with its signed value and written style."""

    span: TextSpan
    value: Decimal
    currency: str | None = None
    has_decimal: bool = False

    def __post_init__(self) -> None:
        _validate_span(self.span)

        if not self.value.is_finite():
            raise ValueError("A mixed number must have a finite value.")

        if self.currency is not None and not re.fullmatch(
            CURRENCY_PREFIX,
            self.currency,
        ):
            raise ValueError("Unsupported currency prefix.")

        if not self.has_decimal and self.value != self.value.to_integral_value():
            raise ValueError(
                "A fractional value requires a decimal component."
            )

    def as_expression(self) -> NumberExpression:
        """Return the form and kind used by ProcessedPassage."""

        if self.currency is not None:
            return NumberExpression(
                self.span,
                "mixed",
                kind="currency",
            )

        if self.has_decimal:
            return NumberExpression(
                self.span,
                "mixed",
                kind="decimal",
            )

        return NumberExpression(
            self.span,
            "mixed",
            kind="integer",
        )


def parse_digit_scale(
    text: str,
    span: TextSpan | None = None,
) -> MixedNumber | None:
    """Parse exactly one digit expression followed by one scale word."""

    if span is None:
        if not text:
            return None

        span = TextSpan(0, len(text))

    raw = span.extract(text)

    match = re.fullmatch(
        r"(?P<number>\S+)[ \t]+(?P<scale>\S+)",
        raw,
    )

    if match is None:
        return None

    # Check whether the second word is a supported numerical scale.
    multiplier = scale_multiplier(match["scale"])

    if multiplier is None:
        return None

    # Convert the relative digit positions into original passage positions.
    digit_span = TextSpan(
        span.start,
        span.start + match.end("number"),
    )

    parts = parse_digit_parts(text, digit_span)

    if parts is None:
        return None

    value, currency, is_percentage = parts

    # Percentage coefficients are unsupported for mixed expressions.
    if is_percentage:
        return None

    # Calculate the unsigned component before restoring its original sign.
    component = NumberComponent(
        span,
        value.copy_abs(),
        multiplier,
    )

    return MixedNumber(
        span=span,
        value=component.value.copy_sign(value),
        currency=currency,
        has_decimal="." in match["number"],
    )