"""Digit endpoints for numerical ranges."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise

from .numbers import (
    classify_digit_expression,
    find_digit_expressions,
    find_spelled_out_expressions,
)
from .passage import NumberExpression, SpecialNumberExpression, TextSpan
from .references import References, find_references
from .special_numbers import (
    find_dates,
    find_fractions_and_ratios,
    find_times,
)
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


def _range_prefixes(
    text: str,
    refs: References | None,
) -> dict[int, TextSpan]:
    """Map the start of the next word to a preceding 'from' or 'between'."""

    prefixes: dict[int, TextSpan] = {}

    for word, following in pairwise(extract_word_spans(text, refs)):
        if word.extract(text).casefold() not in {"from", "between"}:
            continue

        if re.fullmatch(r"[ \t]+", text[word.end:following.start]):
            prefixes[following.start] = word

    return prefixes


def _connector_units_match(
    text: str,
    left: NumberExpression,
    right: NumberExpression,
) -> bool:
    """Treat spelled-out cardinals as endpoints without a written unit."""

    if left.form == "spelled_out":
        return right.kind != "currency"

    if right.form == "spelled_out":
        return left.kind != "percentage"

    first = parse_digit_endpoint(text, left.span)
    second = parse_digit_endpoint(text, right.span)

    if first is None or second is None:
        return False

    return compatible_digit_units(first, second)


def _connector_candidates(
    text: str,
    refs: References | None = None,
) -> tuple[SpecialNumberExpression, ...]:
    """Generate written range candidates before overlap resolution."""

    numbers = sorted(
        (*find_digit_expressions(text), *find_spelled_out_expressions(text)),
        key=lambda number: number.span.start,
    )

    if len(numbers) < 2:
        return ()

    prefixes = _range_prefixes(text, refs)

    results: list[SpecialNumberExpression] = []

    for left, right in pairwise(numbers):

        # Examine the text between the two numerical expressions.
        gap = text[left.span.end:right.span.start]

        match = re.fullmatch(
            r"[ \t]+(to|and)[ \t]+",
            gap,
            re.IGNORECASE,
        )

        if match is None:
            continue

        connector = match[1].casefold()

        # Retrieve any prefix immediately before the first endpoint.
        prefix = prefixes.get(left.span.start)
        label = prefix.extract(text).casefold() if prefix else ""

        # Check that the prefix and connector form a supported construction.
        if label == "between" and connector == "and":
            format_type = "between_and"

        elif label == "from" and connector == "to":
            format_type = "from_to"

        elif not label and connector == "to":
            format_type = "to"

        else:
            continue

        # Include the prefix in the complete expression when present.
        start = prefix.start if prefix else left.span.start

        span = TextSpan(start, right.span.end)

        # Reject arithmetic and partial numerical expressions.
        if _blocked_side(text, start, -1) or _blocked_side(
            text, span.end - 1, 1
        ):
            continue

        # Ensure the endpoints have compatible units.
        if not _connector_units_match(text, left, right):
            continue

        results.append(
            SpecialNumberExpression(
                span=span,
                kind="range",
                format_type=format_type,
                excluded_spans=(left.span, right.span),
            )
        )

    return tuple(results)


def _select_ranges(
    candidates: Iterable[SpecialNumberExpression],
    protected: Iterable[TextSpan] = (),
) -> tuple[SpecialNumberExpression, ...]:
    """Keep the first valid range at each position, preferring longer matches."""

    ordered = sorted(
        candidates,
        key=lambda item: (
            item.span.start,
            -item.span.end,
            item.kind == "ambiguous",
        ),
    )

    barriers = iter(sorted(protected, key=lambda span: span.start))
    current = next(barriers, None)

    results: list[SpecialNumberExpression] = []

    for candidate in ordered:
        span = candidate.span

        # Finished protected spans cannot affect this or any later candidate.
        while current is not None and current.end <= span.start:
            current = next(barriers, None)

        # Reject candidates overlapping a protected expression.
        if current is not None and current.start < span.end:
            continue

        # Reject candidates overlapping a previously accepted range.
        if results and span.start < results[-1].span.end:
            continue

        results.append(candidate)

    return tuple(results)


def find_connector_ranges(
    text: str,
    refs: References | None = None,
) -> tuple[SpecialNumberExpression, ...]:
    """Return non-overlapping written ranges in source order."""

    return _select_ranges(_connector_candidates(text, refs))


def find_ranges(
    text: str,
    refs: References | None = None,
) -> tuple[SpecialNumberExpression, ...]:
    """Return ranges and ambiguous dash expressions, respecting earlier recognisers."""

    if refs is None:
        refs = find_references(text)

    # Collect both types of range candidates.
    candidates = (
        *find_dash_ranges(text, refs),
        *_connector_candidates(text, refs),
    )

    if not candidates:
        return ()

    # Protect URLs and email addresses.
    protected = [*refs.urls, *refs.emails]

    # Protect previously recognised special numerical expressions.
    for recognise in (find_dates, find_times, find_fractions_and_ratios):
        protected.extend(
            item.span for item in recognise(text, refs=refs)
        )

    return _select_ranges(candidates, protected)