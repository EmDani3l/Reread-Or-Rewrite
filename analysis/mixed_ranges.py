"""Resolved endpoints and ranges containing mixed numerical expressions."""

import re
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Literal, get_args

from .mixed_numbers import ParsedComponent, parse_digit_component
from .passage import SpecialNumberExpression, TextSpan
from .words import CURRENCY_PREFIX


EndpointForm = Literal["digits", "spelled_out", "mixed"]

RangeFormat = Literal[
    "dash_range",
    "to",
    "from_to",
    "between_and",
]

RangeDirection = Literal[
    "ascending",
    "descending",
    "equal",
]


_SCALES = (100, 1_000, 1_000_000, 1_000_000_000)


@dataclass(frozen=True)
class RangeEndpoint:
    """An endpoint's original span and form, with its resolved numerical value."""

    span: TextSpan
    value: Decimal
    form: EndpointForm
    scale: int | None = None
    currency: str | None = None
    has_decimal: bool = False
    scale_inherited: bool = False
    currency_inherited: bool = False
    components: tuple[ParsedComponent, ...] = ()

    def __post_init__(self) -> None:
        if not 0 <= self.span.start < self.span.end:
            raise ValueError("Invalid endpoint span.")

        if self.form not in get_args(EndpointForm):
            raise ValueError("Unknown endpoint form.")

        if not self.value.is_finite():
            raise ValueError("Endpoint values must be finite.")

        if (
            not self.has_decimal
            and self.value != self.value.to_integral_value()
        ):
            raise ValueError(
                "A fractional value requires decimal formatting."
            )

        if self.scale is not None and self.scale not in _SCALES:
            raise ValueError("Unsupported numerical scale.")

        if self.scale is not None and len(self.components) > 1:
            raise ValueError(
                "Use component multipliers for multi-part endpoints."
            )

        if self.scale_inherited and (
            self.scale is None or self.form == "mixed"
        ):
            raise ValueError(
                "Only a simple coefficient can inherit a scale."
            )

        if (
            self.form == "digits"
            and self.scale is not None
            and not self.scale_inherited
        ):
            raise ValueError(
                "A digit with an explicit scale has mixed form."
            )

        if self.currency is not None and not re.fullmatch(
            CURRENCY_PREFIX,
            self.currency,
        ):
            raise ValueError("Unsupported currency symbol.")

        if self.currency_inherited and self.currency is None:
            raise ValueError(
                "An inherited currency requires a symbol."
            )

        previous_end = self.span.start

        for component in self.components:
            part = component.part.span

            if not previous_end <= part.start < part.end <= self.span.end:
                raise ValueError(
                    "Components must be ordered inside the endpoint."
                )

            previous_end = part.end


@dataclass(frozen=True)
class MixedNumberRange:
    """A definite range with endpoints in their original reading order."""

    first: RangeEndpoint
    second: RangeEndpoint
    connector_span: TextSpan
    format_type: RangeFormat
    prefix_span: TextSpan | None = None

    def __post_init__(self) -> None:
        left, right = self.first, self.second
        gap = self.connector_span

        if self.format_type not in get_args(RangeFormat):
            raise ValueError("Unknown range format.")

        if not left.span.end <= gap.start < gap.end <= right.span.start:
            raise ValueError(
                "The connector must lie between the endpoints."
            )

        needs_prefix = self.format_type in (
            "from_to",
            "between_and",
        )

        if needs_prefix != (self.prefix_span is not None):
            raise ValueError(
                "Prefix does not match the range format."
            )

        if self.prefix_span is not None:
            prefix = self.prefix_span

            if not 0 <= prefix.start < prefix.end <= left.span.start:
                raise ValueError(
                    "The prefix must precede the first endpoint."
                )

        for endpoint in (left, right):
            if endpoint.scale is None and not any(
                item.part.multiplier > 1
                for item in endpoint.components
            ):
                raise ValueError(
                    "Both endpoints need a resolved scale."
                )

        if left.form == right.form == "spelled_out":
            raise ValueError(
                "Use the ordinary range recogniser for pure cardinals."
            )

        if right.scale_inherited:
            raise ValueError(
                "The second endpoint cannot inherit a scale."
            )

        if left.scale_inherited:
            if left.scale is None or left.scale != right.scale:
                raise ValueError(
                    "Inherited scale must match the second endpoint."
                )

            limit = 1_000 * left.scale

            if max(
                left.value.copy_abs(),
                right.value.copy_abs(),
            ) >= limit:
                raise ValueError(
                    "Shared-scale coefficients must be below 1,000."
                )

        if left.currency != right.currency:
            raise ValueError(
                "Resolved endpoint currencies must match."
            )

        if left.currency_inherited and right.currency_inherited:
            raise ValueError(
                "At least one currency symbol must be explicit."
            )

        if self.format_type == "dash_range" or left.scale_inherited:
            if self.direction != "ascending":
                raise ValueError(
                    "Dash and shared-scale ranges must increase."
                )

    @property
    def span(self) -> TextSpan:
        """Return the complete original range span."""

        start = (
            self.prefix_span.start
            if self.prefix_span
            else self.first.span.start
        )

        return TextSpan(start, self.second.span.end)

    @property
    def direction(self) -> RangeDirection:
        """Determine direction using the fully evaluated values."""

        if self.first.value < self.second.value:
            return "ascending"

        if self.first.value > self.second.value:
            return "descending"

        return "equal"

    @property
    def currency(self) -> str | None:
        """Return the common resolved currency."""

        return self.first.currency

    @property
    def excluded_spans(self) -> tuple[TextSpan, TextSpan]:
        """Return only the original numerical endpoint spans."""

        return self.first.span, self.second.span

    def as_expression(self) -> SpecialNumberExpression:
        """Exclude endpoint text while keeping external connector words."""

        return SpecialNumberExpression(
            span=self.span,
            kind="range",
            format_type=self.format_type,
            excluded_spans=self.excluded_spans,
        )


def _endpoint_span(
    text: str,
    span: TextSpan | None = None,
) -> TextSpan | None:
    """Validate the candidate and trim only surrounding spaces and tabs."""

    if span is None:
        start, end = 0, len(text)
    else:
        start, end = span.start, span.end

        if not 0 <= start < end <= len(text):
            raise ValueError(
                "Endpoint span must cover part of the original text."
            )

    while start < end and text[start] in " \t":
        start += 1

    while end > start and text[end - 1] in " \t":
        end -= 1

    if start == end:
        return None

    if (
        text.find("\n", start, end) != -1
        or text.find("\r", start, end) != -1
    ):
        return None

    return TextSpan(start, end)


def _parse_digit_endpoint(
    text: str,
    span: TextSpan | None = None,
) -> RangeEndpoint | None:
    """Parse one unscaled digit endpoint and preserve its original offsets."""

    original = _endpoint_span(text, span)

    if original is None:
        return None

    fragment = original.extract(text)
    parsed = parse_digit_component(fragment)

    if parsed is None or not parsed.is_unscaled:
        return None

    if parsed.part.span != TextSpan(0, len(fragment)):
        return None

    # The digit parser stores the magnitude and sign separately.
    value = parsed.part.coefficient

    if parsed.sign == "-":
        value = value.copy_negate()

    # A single digit component covers the whole trimmed endpoint.
    component = replace(
        parsed,
        part=replace(
            parsed.part,
            span=original,
        ),
    )

    return RangeEndpoint(
        span=original,
        value=value,
        form="digits",
        currency=component.currency,
        has_decimal=component.has_decimal,
        components=(component,),
    )