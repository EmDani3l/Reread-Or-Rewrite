"""Digit endpoints for numerical ranges."""

import re
from dataclasses import dataclass
from decimal import Decimal

from .numbers import classify_digit_expression
from .passage import SpecialNumberExpression, TextSpan
from .references import References
from .words import CURRENCY_PREFIX, extract_word_spans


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


# Keep the ASCII hyphen first so it is literal inside the character class.
_DASHES = "-‐‑–—"

# Nearby operators can indicate arithmetic or chained expressions.
_OPERATORS = _DASHES + "+−=*/×÷^<>≤≥≠±"

# Capture possible endpoints. The existing digit parser validates them.
_ENDPOINT = rf"[+-]?{CURRENCY_PREFIX}?\d+(?:[.,]\d+)*%?"

_DASH_RANGE = re.compile(
    rf"(?<!\w)(?<!\d[.,])(?P<left>{_ENDPOINT})"
    rf"(?P<gap>[ \t]*[{_DASHES}][ \t]*)"
    rf"(?P<right>{_ENDPOINT})"
)


def _blocked_side(text: str, edge: int, step: int) -> bool:
    """Look outwards from one end of a candidate for arithmetic or a chain."""

    index = edge + step

    # Reject additional currency or percentage symbols.
    if 0 <= index < len(text) and text[index] in "%$£€¥":
        return True

    # Look past whitespace and surrounding parentheses.
    skip = " \t(" if step == -1 else " \t)"

    while 0 <= index < len(text) and text[index] in skip:
        index += step

    if not 0 <= index < len(text):
        return False

    # Reject nearby mathematical operators and additional dashes.
    if text[index] in _OPERATORS:
        return True

    # A neighbouring number can make a sign binary, as in "5 +10–20".
    if step == -1 and text[edge] in "+-" and text[index].isdigit():
        return True

    # Reject attached arithmetic and function calls such as 2(10-20) or O(10–20).
    if text[index - step] in "()" and text[index].isalnum():
        return True

    # Allow "Pages: 10–20" but reject a neighbouring time or ratio.
    if text[index] == ":":
        index += step

        while 0 <= index < len(text) and text[index] in " \t":
            index += step

        return 0 <= index < len(text) and text[index].isdigit()

    return False


def find_dash_ranges(
    text: str,
    refs: References | None = None,
) -> tuple[SpecialNumberExpression, ...]:
    """Find ascending digit ranges and ambiguous spaced ASCII hyphens."""

    words = extract_word_spans(text, refs)

    starts = {word.start for word in words}
    ends = {word.end for word in words}

    results: list[SpecialNumberExpression] = []

    for match in _DASH_RANGE.finditer(text):

        # Require complete written-word boundaries.
        if match.start() not in starts or match.end() not in ends:
            continue

        span = TextSpan(*match.span())

        # Reject arithmetic, chained expressions and partial matches.
        if _blocked_side(text, span.start, -1) or _blocked_side(
            text, span.end - 1, 1
        ):
            continue

        gap = match["gap"]
        dash = gap.strip()

        # Signed endpoints require an en dash or em dash.
        signed = match["left"][0] in "+-" or match["right"][0] in "+-"

        if signed and dash not in "–—":
            continue

        # Validate each endpoint using Phase 3.5.3.5.5.1.
        left = parse_digit_endpoint(
            text,
            TextSpan(*match.span("left")),
        )

        right = parse_digit_endpoint(
            text,
            TextSpan(*match.span("right")),
        )

        if left is None or right is None:
            continue

        # Require compatible units and strictly ascending values.
        if not compatible_digit_units(left, right) or left.value >= right.value:
            continue

        # A spaced ASCII hyphen may represent subtraction.
        ambiguous = dash == "-" and gap != "-"

        results.append(
            SpecialNumberExpression(
                span=span,
                kind="ambiguous" if ambiguous else "range",
                format_type="range_or_subtraction" if ambiguous else "dash_range",
                excluded_spans=(left.span, right.span),
            )
        )

    return tuple(results)