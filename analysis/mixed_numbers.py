"""Building blocks for mixed numerical expressions."""

import re
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from collections.abc import Sequence
from collections.abc import Iterator
from typing import Literal
from bisect import bisect_right

from .numbers import parse_cardinal_value, parse_digit_parts
from .passage import NumberExpression, TextSpan
from .words import CURRENCY_PREFIX, extract_word_spans
from .references import find_references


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
    components: tuple["ParsedComponent", ...] = field(
        default=(),
        kw_only=True,
        compare=False,
        repr=False,
    )

    @property
    def coefficient_forms(self) -> tuple[str, ...]:
        """Return each coefficient's form in reading order."""

        return tuple(
            item.coefficient_form
            for item in self.components
        )

    @property
    def form_changes(self) -> int:
        """Count switches between digit and spelled-out coefficients."""

        forms = self.coefficient_forms

        return sum(
            left != right
            for left, right in zip(forms, forms[1:])
        )

    def component_texts(self, text: str) -> tuple[str, ...]:
        """Extract the original wording of each component."""

        return tuple(
            item.part.span.extract(text)
            for item in self.components
        )

    def separators(self, text: str) -> tuple[str, ...]:
        """Extract the exact gaps between neighbouring components."""

        return tuple(
            text[left.part.span.end:right.part.span.start]
            for left, right in zip(
                self.components,
                self.components[1:],
            )
        )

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


@dataclass(frozen=True)
class ParsedComponent:
    """A numerical component with its original written form and formatting."""

    part: NumberComponent
    sign: str | None
    currency: str | None
    has_decimal: bool
    coefficient_form: Literal["digits", "spelled_out"] = "digits"

    @property
    def is_unscaled(self) -> bool:
        return self.part.multiplier == 1

def component_group_form(
    group: Sequence[ParsedComponent],
) -> Literal["digits", "spelled_out", "mixed"] | None:
    """Classify the written form of a group after component validation."""

    if not group:
        return None

    has_scale = any(
        not item.is_unscaled
        for item in group
    )

    # Without a scale, only a single component is supported.
    if not has_scale:
        if len(group) != 1:
            return None

        return group[0].coefficient_form

    # A written scale combined with any digit coefficient is mixed.
    if any(item.coefficient_form == "digits" for item in group):
        return "mixed"

    # Every coefficient and scale was written using words.
    return "spelled_out"

def parse_digit_component(
    text: str,
    span: TextSpan | None = None,
) -> ParsedComponent | None:
    """Parse one digit coefficient with an optional scale word."""

    if span is None:
        if not text:
            return None

        span = TextSpan(0, len(text))

    raw = span.extract(text)

    match = re.fullmatch(
        r"(?P<number>\S+)(?:[ \t]+(?P<scale>\S+))?",
        raw,
    )

    if match is None:
        return None

    # An omitted scale represents an unscaled numerical component.
    scale = match["scale"]

    multiplier = 1 if scale is None else scale_multiplier(scale)

    if multiplier is None:
        return None

    # Preserve the digit component's original passage positions.
    digit_span = TextSpan(
        span.start,
        span.start + match.end("number"),
    )

    parts = parse_digit_parts(text, digit_span)

    if parts is None:
        return None

    value, currency, is_percentage = parts

    if is_percentage:
        return None

    # Preserve explicit signs and decimal notation.
    written = match["number"]

    return ParsedComponent(
        part=NumberComponent(
            span,
            value.copy_abs(),
            multiplier,
        ),
        sign=written[0] if written[0] in "+-" else None,
        currency=currency,
        has_decimal="." in written,
    )


def can_follow_component(
    previous: ParsedComponent,
    candidate: ParsedComponent,
) -> bool:
    """Check the two components only. The caller checks the text between them."""

    # Decimal components and unscaled remainders terminate a group.
    if previous.is_unscaled or previous.has_decimal:
        return False

    # Signs and currencies are only allowed on the first component.
    if candidate.sign is not None or candidate.currency is not None:
        return False

    left = previous.part
    right = candidate.part

    return (
        left.coefficient > 0
        and 0 < right.coefficient < 1_000
        and right.multiplier < left.multiplier
        and right.value < left.multiplier
    )


def parse_digit_scale(
    text: str,
    span: TextSpan | None = None,
) -> MixedNumber | None:
    """Parse exactly one digit expression followed by one scale word."""

    parsed = parse_digit_component(text, span)

    if parsed is None or parsed.is_unscaled:
        return None

    value = parsed.part.value

    if parsed.sign == "-":
        value = value.copy_negate()

    return MixedNumber(
        span=parsed.part.span,
        value=value,
        currency=parsed.currency,
        has_decimal=parsed.has_decimal,
        components=(parsed,),
    )

# A possible remainder may be the start of another numerical expression.
_REMAINDER_SUFFIX = re.compile(
    r"[ \t]*%"                              # Spaced percentage
    r"|[ \t]*[ap]\.?m\b"                    # AM, PM, a.m. or p.m.
    r"|[-‐‑–—][^\W\d_]"                     # Hyphenated compound
    r"|(?:[ \t]*[-‐‑–—−:/⁄∕+*×÷=^][ \t]*"  # Numeric separator or operator
    r"|[ \t]+to[ \t]+)"                     # Written range
    rf"[+-]?{CURRENCY_PREFIX}?\d",
    re.IGNORECASE,
)

_ONE_PHRASE = re.compile(
    r"[ \t]+(?:another|by[ \t]+one|at[ \t]+a[ \t]+time)\b",
    re.IGNORECASE,
)

_WRITTEN_SUFFIX = re.compile(
    r"[ \t]+(?:per[ \t]*cent|o['’]clock|halves|thirds|quarters"
    r"|and[ \t]+a[ \t]+(?:half|quarter))\b",
    re.IGNORECASE,
)

_UNIT_FRACTION = re.compile(
    r"[ \t]+(?:half|third|quarter)\b",
    re.IGNORECASE,
)

_DAY_MONTH_YEAR = re.compile(
    r"(?:0?[1-9]|[12]\d|3[01])[ \t]+"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?"
    r"|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?"
    r"|nov(?:ember)?|dec(?:ember)?)\.?[ \t]+\d{4}\b",
    re.IGNORECASE,
)

_REMAINDER_RANGE_GAP = re.compile(
    r"(?:[ \t]+to[ \t]+|[ \t]*[-‐‑–—−][ \t]*)",
    re.IGNORECASE,
)

def _scale_follows(
    text: str,
    words: tuple[TextSpan, ...],
    index: int,
) -> bool:
    """Check for an adjacent scale word separated only by spaces or tabs."""

    if index + 1 >= len(words):
        return False

    following = words[index + 1]

    gap = text[words[index].end:following.start]

    return (
        re.fullmatch(r"[ \t]+", gap) is not None
        and scale_multiplier(following.extract(text)) is not None
    )


_DIGIT_AFTER_HUNDRED = re.compile(
    r"[ \t]+(?:and[ \t]+)?\d",
    re.IGNORECASE,
)


def _parse_spelled_scaled_component(
    text: str,
    words: tuple[TextSpan, ...],
    start: int,
) -> tuple[ParsedComponent, int] | None:
    """Read a spelled-out scaled component, including hundreds before digits."""

    for scale_index in range(start + 1, min(start + 6, len(words))):
        scale_word = words[scale_index]
        gap = text[words[scale_index - 1].end:scale_word.start]

        if not re.fullmatch(r"[ \t]+", gap):
            return None

        multiplier = scale_multiplier(scale_word.extract(text))

        if multiplier is None:
            continue

        span = TextSpan(words[start].start, scale_word.end)

        if multiplier == 100:
            # Keep looking in expressions such as "two hundred thousand".
            if not _DIGIT_AFTER_HUNDRED.match(text, scale_word.end):
                continue

            if scale_index != start + 1:
                return None

            value = parse_cardinal_value(span.extract(text))

            if value is None or not 100 <= value <= 900 or value % 100:
                return None

            coefficient = value // 100

        else:
            coefficient_span = TextSpan(
                words[start].start,
                words[scale_index - 1].end,
            )

            coefficient_text = coefficient_span.extract(text)

            if coefficient_text.casefold() == "a":
                coefficient = 1
            else:
                coefficient = parse_cardinal_value(coefficient_text)

            if coefficient is None or not 0 < coefficient < 1_000:
                return None

        candidate = ParsedComponent(
            part=NumberComponent(
                span,
                Decimal(coefficient),
                multiplier,
            ),
            sign=None,
            currency=None,
            has_decimal=False,
            coefficient_form="spelled_out",
        )

        return candidate, scale_index + 1

    return None


def _parse_spelled_remainder(
    text: str,
    words: tuple[TextSpan, ...],
    start: int,
) -> tuple[ParsedComponent, int] | None:
    """Read the longest complete cardinal below 1,000 at this word index."""

    # The longest supported form is "nine hundred and ninety nine".
    stop = start + 1

    while stop < min(start + 5, len(words)):
        gap = text[words[stop - 1].end:words[stop].start]

        if not re.fullmatch(r"[ \t]+", gap):
            break

        stop += 1

    for end in range(stop, start, -1):
        span = TextSpan(words[start].start, words[end - 1].end)
        value = parse_cardinal_value(span.extract(text))

        if value is None:
            continue

        # Never shorten an out-of-range cardinal to force a match.
        if not 0 < value < 1_000:
            return None

        candidate = ParsedComponent(
            part=NumberComponent(span, Decimal(value)),
            sign=None,
            currency=None,
            has_decimal=False,
            coefficient_form="spelled_out",
        )

        return candidate, end

    return None


def _remainder_has_conflicting_context(
    text: str,
    words: tuple[TextSpan, ...],
    candidate: ParsedComponent,
    next_index: int,
) -> bool:
    """Leave phrases and other numerical expressions for their own recognisers."""

    span = candidate.part.span

    # Existing digit-based exclusions.
    if _REMAINDER_SUFFIX.match(text, span.end):
        return True

    # Written percentages, times and fractional expressions.
    if _WRITTEN_SUFFIX.match(text, span.end):
        return True

    # Ordinary phrases involving the word "one".
    if (
        span.extract(text).casefold() == "one"
        and _ONE_PHRASE.match(text, span.end)
    ):
        return True

    # Expressions such as "one half" and "1 quarter".
    if (
        candidate.part.coefficient == 1
        and _UNIT_FRACTION.match(text, span.end)
    ):
        return True

    # Potential day-month-year dates.
    if _DAY_MONTH_YEAR.match(text, span.start):
        return True

    # Check for ranges with spelled-out right endpoints.
    right = next_index

    if (
        right < len(words)
        and words[right].extract(text).casefold() == "to"
    ):
        right += 1

    if right >= len(words):
        return False

    gap = text[span.end:words[right].start]

    if not _REMAINDER_RANGE_GAP.fullmatch(gap):
        return False

    endpoint = words[right].extract(text)

    if endpoint.casefold() == "a":
        return _scale_follows(text, words, right)

    return parse_cardinal_value(endpoint) is not None


def _parse_remainder(
    text: str,
    words: tuple[TextSpan, ...],
    index: int,
    previous: ParsedComponent,
) -> tuple[ParsedComponent, int] | None:
    """Read one final digit-based or spelled-out remainder."""

    if index >= len(words) or previous.has_decimal or previous.is_unscaled:
        return None

    has_and = words[index].extract(text).casefold() == "and"
    number_index = index + 1 if has_and else index

    if number_index >= len(words):
        return None

    word = words[number_index]
    gap = text[previous.part.span.end:word.start]

    pattern = r"[ \t]+and[ \t]+" if has_and else r"[ \t]+"

    if not re.fullmatch(pattern, gap, re.IGNORECASE):
        return None

    candidate = parse_digit_component(text, word)

    if candidate is not None:
        next_index = number_index + 1
    else:
        parsed = _parse_spelled_remainder(text, words, number_index)

        if parsed is None:
            return None

        candidate, next_index = parsed

    # Check boundaries after the whole candidate, including multi-word ones.
    if _scale_follows(text, words, next_index - 1):
        return None

    if _remainder_has_conflicting_context(
        text,
        words,
        candidate,
        next_index,
    ):
        return None

    if not candidate.is_unscaled or not can_follow_component(previous, candidate):
        return None

    if has_and and (candidate.has_decimal or candidate.part.coefficient >= 100):
        return None

    return candidate, next_index

def parse_scale_group(
    text: str,
    words: tuple[TextSpan, ...],
    start: int = 0,
) -> tuple[MixedNumber, int] | None:
    """Read descending scaled pairs and at most one final remainder."""

    if start < 0 or start >= len(words):
        return None

    # Avoid restarting inside a fraction, ratio or time.
    if start > 0:
        previous = words[start - 1]

        gap = text[previous.end:words[start].start]

        if (
            text[previous.end - 1].isdigit()
            and re.fullmatch(r"[ \t]*[/:⁄∕][ \t]*", gap)
        ):
            return None

    group: list[ParsedComponent] = []
    index = start

    while index + 1 < len(words):
        if group:
            gap = text[group[-1].part.span.end:words[index].start]

            if not re.fullmatch(r"[ \t]+", gap):
                break

        pair = TextSpan(
            words[index].start,
            words[index + 1].end,
        )

        candidate = parse_digit_component(text, pair)

        if candidate is not None and not candidate.is_unscaled:
            next_index = index + 2

        else:
            parsed = _parse_spelled_scaled_component(
                text,
                words,
                index,
            )

            if parsed is None:
                break

            candidate, next_index = parsed

        if _scale_follows(text, words, next_index - 1):
            break

        if group and not can_follow_component(group[-1], candidate):
            break

        group.append(candidate)
        index = next_index

    if not group:
        return None

    # Attempt to consume one final unscaled remainder.
    remainder = _parse_remainder(
        text,
        words,
        index,
        group[-1],
    )

    if remainder is not None:
        candidate, index = remainder
        group.append(candidate)

    # Entirely spelled-out expressions retain their existing classification.
    if component_group_form(group) != "mixed":
        return None

    first = group[0]

    span = TextSpan(
        first.part.span.start,
        group[-1].part.span.end,
    )

    # Preserve sufficient precision for the combined numerical value.
    with localcontext() as context:
        width = span.end - span.start
        scale_width = len(str(max(_SCALES.values())))

        context.prec = max(
            context.prec,
            width + scale_width,
        )

        total = sum(
            (item.part.value for item in group),
            Decimal("0"),
        )

    # Apply the original sign to the complete numerical quantity.
    if first.sign == "-":
        total = total.copy_negate()

    number = MixedNumber(
        span=span,
        value=total,
        currency=first.currency,
        has_decimal=any(item.has_decimal for item in group),
        components=tuple(group),
    )

    return number, index

def _merge_excluded_spans(
    text: str,
    spans: tuple[TextSpan, ...],
) -> tuple[TextSpan, ...]:
    """Validate, sort and merge overlapping or adjacent exclusions."""

    merged: list[TextSpan] = []

    for span in sorted(spans, key=lambda item: item.start):
        if not 0 <= span.start < span.end <= len(text):
            raise ValueError(
                "Excluded spans must cover part of the original text."
            )

        if merged and span.start <= merged[-1].end:
            previous = merged[-1]

            merged[-1] = TextSpan(
                previous.start,
                max(previous.end, span.end),
            )
        else:
            merged.append(span)

    return tuple(merged)


def _unprotected_word_groups(
    words: tuple[TextSpan, ...],
    exclusions: tuple[TextSpan, ...],
) -> Iterator[tuple[TextSpan, ...]]:
    """Yield consecutive words between sorted, merged exclusions."""

    index = 0

    for blocked in exclusions:
        start = index

        # Keep words that end at or before this exclusion.
        while (
            index < len(words)
            and words[index].end <= blocked.start
        ):
            index += 1

        if start < index:
            yield words[start:index]

        # Skip any word touched by the exclusion, even partially.
        while (
            index < len(words)
            and words[index].start < blocked.end
        ):
            index += 1

    # Include any remaining words after the final exclusion.
    if index < len(words):
        yield words[index:]


_NUMERIC_JOIN = re.compile(
    r"[ \t]*[:∶/⁄∕‐‑–—−-][ \t]*"
)


def _is_embedded_start(
    text: str,
    words: tuple[TextSpan, ...],
    index: int,
) -> bool:
    """Reject starts inside identifiers, numeric pairs and shared-scale ranges."""

    if index == 0:
        return False

    previous = words[index - 1]
    current = words[index]

    gap = text[previous.end:current.start]

    # Avoid restarting inside identifiers such as report_5.
    if gap == "_":
        return True

    # Avoid restarting inside version-style expressions such as v2.3.
    if (
        gap == "."
        and text[previous.end - 1].isdigit()
        and text[current.start].isdigit()
    ):
        return True

    # Examples: 1/2 million, 2:3 million and 2–5 million.
    if _NUMERIC_JOIN.fullmatch(gap):
        return parse_digit_component(text, previous) is not None

    if index < 2:
        return False

    left = words[index - 2]
    connector = text[left.end:current.start]

    # Shared-scale ranges such as "2 to 5 million".
    if re.fullmatch(
        r"[ \t]+to[ \t]+",
        connector,
        re.IGNORECASE,
    ):
        return parse_digit_component(text, left) is not None

    # Shared-scale ranges such as "between 2 and 5 million".
    if index >= 3 and re.fullmatch(
        r"[ \t]+and[ \t]+",
        connector,
        re.IGNORECASE,
    ):
        prefix = text[words[index - 3].start:left.start]

        if re.fullmatch(
            r"between[ \t]+",
            prefix,
            re.IGNORECASE,
        ):
            return parse_digit_component(text, left) is not None

    return False


def find_mixed_numbers(
    text: str,
    words: tuple[TextSpan, ...] | None = None,
    excluded_spans: tuple[TextSpan, ...] = (),
) -> tuple[MixedNumber, ...]:
    """Find mixed numbers outside references and supplied exclusions.

    All word spans and exclusions must refer to the original text.
    """

    refs = find_references(text)

    if words is None:
        words = extract_word_spans(text, refs)
    else:
        previous_end = 0

        for word in words:
            if not previous_end <= word.start < word.end <= len(text):
                raise ValueError(
                    "Word spans must be in bounds, ordered and non-overlapping."
                )

            previous_end = word.end

    exclusions = _merge_excluded_spans(
        text,
        refs.urls + refs.emails + excluded_spans,
    )

    results: list[MixedNumber] = []

    for group in _unprotected_word_groups(words, exclusions):
        index = 0

        while index + 1 < len(group):
            if _is_embedded_start(text, group, index):
                index += 1
                continue

            parsed = parse_scale_group(text, group, index)

            if parsed is None:
                index += 1
                continue

            number, index = parsed

            results.append(number)

    return tuple(results)


def exclude_mixed_overlaps(
    expressions: tuple[NumberExpression, ...],
    mixed_numbers: tuple[MixedNumber, ...],
) -> tuple[NumberExpression, ...]:
    """Keep ordinary digit and cardinal matches outside mixed numbers.

    Pass mixed_numbers directly from find_mixed_numbers() on the same text.
    The ordinary expressions may be supplied in any order.
    """

    if not expressions or not mixed_numbers:
        return expressions

    ends = [
        number.span.end
        for number in mixed_numbers
    ]

    kept: list[NumberExpression] = []

    for expression in expressions:
        span = expression.span

        # Find the first mixed number ending after this expression starts.
        index = bisect_right(ends, span.start)

        if (
            index == len(ends)
            or span.end <= mixed_numbers[index].span.start
        ):
            kept.append(expression)

    return tuple(kept)