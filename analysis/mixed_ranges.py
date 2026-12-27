"""Resolved endpoints and ranges containing mixed numerical expressions."""

import re
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from typing import Literal, get_args

from .mixed_numbers import (
    NumberComponent,
    ParsedComponent,
    parse_digit_component,
    parse_scale_group,
    scale_multiplier,
)
from .numbers import parse_cardinal_value
from .passage import SpecialNumberExpression, TextSpan
from .words import CURRENCY_PREFIX, extract_word_spans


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


def _spelled_group_ends(
    fragment: str,
    words: tuple[TextSpan, ...],
) -> list[tuple[int, int]]:
    """Return each group's exclusive word index and multiplier."""
    ends: list[tuple[int, int]] = []
    hundred_end = None

    for index, word in enumerate(words, start=1):
        multiplier = scale_multiplier(word.extract(fragment).casefold())

        if multiplier == 100:
            hundred_end = index

        elif multiplier is not None and multiplier >= 1_000:
            # In "two hundred and fifty thousand",
            # 250 is one coefficient.
            ends.append((index, multiplier))
            hundred_end = None

    # A hundred in the final, sub-thousand part
    # stands on its own.
    if hundred_end is not None:
        ends.append((hundred_end, 100))

    # Include any remaining unscaled number words.
    if not ends or ends[-1][0] < len(words):
        ends.append((len(words), 1))

    return ends


def _parse_spelled_endpoint(
    text: str,
    span: TextSpan | None = None,
) -> RangeEndpoint | None:
    """Recognise one complete English cardinal and retain its written parts."""
    original = _endpoint_span(text, span)

    if original is None:
        return None

    fragment = original.extract(text)
    value = parse_cardinal_value(fragment)

    if value is None:
        return None

    words = extract_word_spans(fragment)

    if not words:
        return None

    components: list[ParsedComponent] = []
    total = Decimal(0)
    start = 0

    groups = _spelled_group_ends(fragment, words)

    for end, multiplier in groups:
        # Leave a connecting "and" in the gap between components.
        if start and words[start].extract(fragment).casefold() == "and":
            start += 1

        if start >= end:
            return None

        local = TextSpan(
            words[start].start,
            words[end - 1].end,
        )

        # Reuse the original value for a single-component endpoint.
        group_value = value

        if len(groups) > 1:
            group_value = parse_cardinal_value(local.extract(fragment))

        if group_value is None:
            return None

        coefficient, remainder = divmod(
            Decimal(group_value),
            multiplier,
        )

        if remainder:
            return None

        # Translate local positions back into the original passage.
        absolute = TextSpan(
            original.start + local.start,
            original.start + local.end,
        )

        components.append(
            ParsedComponent(
                part=NumberComponent(
                    absolute,
                    coefficient,
                    multiplier,
                ),
                sign=None,
                currency=None,
                has_decimal=False,
                coefficient_form="spelled_out",
            )
        )

        total += coefficient * multiplier
        start = end

    # Verify that component extraction preserved the original value.
    if total != value:
        return None

    scale = None

    if len(components) == 1 and not components[0].is_unscaled:
        scale = components[0].part.multiplier

    return RangeEndpoint(
        span=original,
        value=Decimal(value),
        form="spelled_out",
        scale=scale,
        components=tuple(components),
    )


def _parse_mixed_endpoint(
    text: str,
    span: TextSpan | None = None,
) -> RangeEndpoint | None:
    """Parse one complete scaled number containing at least one digit."""
    original = _endpoint_span(text, span)

    if original is None:
        return None

    fragment = original.extract(text)
    words = extract_word_spans(fragment)

    if not words:
        return None

    parsed = parse_scale_group(fragment, words, 0)

    if parsed is None:
        return None

    number, next_index = parsed

    # Require complete consumption of both words and characters.
    if next_index != len(words) or number.span != TextSpan(0, len(fragment)):
        return None

    # Convert each local component span to its position in the passage.
    components: list[ParsedComponent] = []

    for component in number.components:
        local = component.part.span

        absolute = TextSpan(
            original.start + local.start,
            original.start + local.end,
        )

        part = replace(component.part, span=absolute)
        components.append(replace(component, part=part))

    # Only single-component scaled endpoints have an explicit scale.
    scale = None

    if len(components) == 1 and not components[0].is_unscaled:
        scale = components[0].part.multiplier

    return RangeEndpoint(
        span=original,
        value=number.value,
        form="mixed",
        scale=scale,
        currency=number.currency,
        has_decimal=number.has_decimal,
        components=tuple(components),
    )


def parse_range_endpoint(
    text: str,
    span: TextSpan | None = None,
) -> RangeEndpoint | None:
    """Parse one complete endpoint without inferring a scale or currency."""
    candidate = text if span is None else span.extract(text)

    # Entirely written endpoints cannot contain digits.
    if not any(char.isdecimal() for char in candidate):
        return _parse_spelled_endpoint(text, span)

    # Try an ordinary digit expression first.
    digits = _parse_digit_endpoint(text, span)

    if digits is not None:
        return digits

    # Remaining supported candidates must be mixed expressions.
    return _parse_mixed_endpoint(text, span)


@dataclass(frozen=True)
class EndpointResolution:
    """The outcome of resolving two mixed range endpoints."""

    first: RangeEndpoint
    second: RangeEndpoint
    reason: str | None = None

    @property
    def status(self) -> Literal["resolved", "ambiguous"]:
        return "resolved" if self.reason is None else "ambiguous"


def _has_written_scale(endpoint: RangeEndpoint) -> bool:
    """Check for a single explicit scale or scaled numerical components."""
    return endpoint.scale is not None or any(
        not component.is_unscaled
        for component in endpoint.components
    )


def _resolve_endpoint_scales(
    first: RangeEndpoint,
    second: RangeEndpoint,
    *,
    is_dash: bool,
) -> EndpointResolution:
    """Resolve a pair already known to contain at least one written scale."""

    # Independently scaled endpoints retain their original values.
    if _has_written_scale(first):
        if not _has_written_scale(second):
            return EndpointResolution(
                first,
                second,
                "reverse_scale_inheritance",
            )

        if is_dash and first.value >= second.value:
            return EndpointResolution(
                first,
                second,
                "non_ascending_dash",
            )

        return EndpointResolution(first, second)

    # The first endpoint requires scale inheritance.
    scale = second.scale

    if (
        scale is None
        or len(first.components) != 1
        or len(second.components) != 1
    ):
        return EndpointResolution(
            first,
            second,
            "complex_scale_inheritance",
        )

    # Both coefficients must have magnitudes below 1,000.
    right_coefficient = second.components[0].part.coefficient

    if (
        first.value.copy_abs() >= 1_000
        or right_coefficient.copy_abs() >= 1_000
    ):
        return EndpointResolution(
            first,
            second,
            "coefficient_too_large",
        )

    # Reserve sufficient precision for exact scale multiplication.
    with localcontext() as context:
        context.prec = max(
            context.prec,
            len(first.value.as_tuple().digits) + len(str(scale)),
        )

        value = first.value * scale

    # Inherited scales must produce a strictly ascending range.
    if value >= second.value:
        return EndpointResolution(
            first,
            second,
            "non_ascending_inheritance",
        )

    updated = replace(
        first,
        value=value,
        scale=scale,
        scale_inherited=True,
    )

    return EndpointResolution(updated, second)


def _resolve_endpoint_currencies(
    first: RangeEndpoint,
    second: RangeEndpoint,
) -> EndpointResolution:
    """Share a symbol only when exactly one endpoint supplies it."""

    # Both endpoints already agree, including when neither has a currency.
    if first.currency == second.currency:
        return EndpointResolution(first, second)

    if first.currency is None:
        first = replace(
            first,
            currency=second.currency,
            currency_inherited=True,
        )

    elif second.currency is None:
        second = replace(
            second,
            currency=first.currency,
            currency_inherited=True,
        )

    else:
        return EndpointResolution(
            first,
            second,
            "incompatible_currencies",
        )

    return EndpointResolution(first, second)


def resolve_range_endpoints(
    first: RangeEndpoint,
    second: RangeEndpoint,
    *,
    is_dash: bool = False,
) -> EndpointResolution | None:
    """Resolve two freshly parsed endpoints.

    Return None for candidates outside mixed range recognition.
    Ambiguous results retain both original endpoints.
    """

    # Prevent repeated scale or currency inheritance.
    if any(
        endpoint.scale_inherited or endpoint.currency_inherited
        for endpoint in (first, second)
    ):
        return None

    # Entirely spelled-out ranges belong to ordinary range recognition.
    if first.form == second.form == "spelled_out":
        return None

    # At least one endpoint must contain an explicit written scale.
    if not (
        _has_written_scale(first)
        or _has_written_scale(second)
    ):
        return None

    # Resolve currency compatibility before attempting scale inheritance.
    currencies = _resolve_endpoint_currencies(first, second)

    if currencies.reason is not None:
        return currencies

    result = _resolve_endpoint_scales(
        currencies.first,
        currencies.second,
        is_dash=is_dash,
    )

    # Discard provisional currency inheritance if scale resolution fails.
    if result.reason is not None:
        return EndpointResolution(
            first,
            second,
            result.reason,
        )

    return result