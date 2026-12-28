"""Combine numerical recognisers while preserving the original passage."""

from collections.abc import Iterable
from dataclasses import dataclass, replace

from .mixed_numbers import MixedNumber, find_mixed_numbers
from .mixed_ranges import (
    MixedNumberRange,
    _overlap_check,
    find_mixed_ranges,
)
from .numbers import (
    find_digit_expressions,
    find_spelled_out_expressions,
)
from .passage import (
    NumberExpression,
    ProcessedPassage,
    SpecialNumberExpression,
    TextSpan,
)
from .structure import find_list_markers
from .ranges import find_ranges
from .references import exclude_references, find_references
from .special_numbers import (
    find_dates,
    find_fractions_and_ratios,
    find_times,
)


NumericHit = (
    NumberExpression
    | SpecialNumberExpression
    | MixedNumber
    | MixedNumberRange
)


@dataclass(frozen=True)
class NumericalAnalysis:
    """One entry per accepted occurrence, in original passage order."""

    expressions: tuple[NumericHit, ...] = ()

    @property
    def count(self) -> int:
        return len(self.expressions)

    @property
    def ordinary_numbers(self) -> tuple[NumberExpression, ...]:
        return tuple(
            item
            for item in self.expressions
            if isinstance(item, NumberExpression)
        )

    @property
    def special_numbers(self) -> tuple[SpecialNumberExpression, ...]:
        return tuple(
            item
            for item in self.expressions
            if isinstance(item, SpecialNumberExpression)
        )

    @property
    def mixed_numbers(self) -> tuple[MixedNumber, ...]:
        return tuple(
            item
            for item in self.expressions
            if isinstance(item, MixedNumber)
        )

    @property
    def mixed_ranges(self) -> tuple[MixedNumberRange, ...]:
        return tuple(
            item
            for item in self.expressions
            if isinstance(item, MixedNumberRange)
        )


def preprocess_numbers(
    passage: ProcessedPassage,
    *,
    excluded_spans: tuple[TextSpan, ...] = (),
) -> ProcessedPassage:
    """Recognise numerical expressions in a passage with extracted words.

    Preserve original text, written word positions and existing
    linguistic information. Resolve numerical overlaps according
    to the established recognition priority.
    """
    text = passage.original_text
    refs = find_references(text)
    markers = find_list_markers(text)
    marker_spans = tuple(marker.span for marker in markers)
    excluded_spans = excluded_spans + marker_spans

    words = tuple(
        word.span
        for word in passage.words
    )

    # References and caller-supplied exclusions have highest priority.
    protected = list(
        refs.urls + refs.emails + excluded_spans
    )

    accepted: list[NumericHit] = []

    def accept(candidates: Iterable[NumericHit]) -> None:
        """Accept candidates that do not overlap higher-priority results."""
        blocked = _overlap_check(protected)
        cursor = 0

        # Within a category, prefer earlier and longer expressions.
        for item in sorted(
            candidates,
            key=lambda x: (x.span.start, -x.span.end),
        ):
            span = item.span

            if span.start < cursor or blocked(span):
                continue

            accepted.append(item)
            protected.append(span)

            cursor = span.end

    # Priority 1: Special numerical formats.
    accept(find_dates(text, refs=refs))
    accept(find_times(text, refs=refs))
    accept(find_fractions_and_ratios(text, refs=refs))

    # Priority 2: Mixed numerical ranges.
    accept(
        find_mixed_ranges(
            text,
            words,
            excluded_spans=excluded_spans,
        )
    )

    # Priority 3: Ordinary numerical ranges.
    accept(find_ranges(text))

    # Priority 4: Independent mixed numerical expressions.
    occupied = tuple(
        sorted(protected, key=lambda span: span.start)
    )

    accept(
        find_mixed_numbers(
            text,
            words=words,
            excluded_spans=occupied,
        )
    )

    # Priority 5: Remaining digit and spelled-out expressions.
    accept(find_digit_expressions(text))
    accept(find_spelled_out_expressions(text))

    # Restore the original passage order across all categories.
    accepted.sort(key=lambda item: item.span.start)

    analysis = NumericalAnalysis(
        expressions=tuple(accepted),
    )

    # Derive the existing passage fields from accepted expressions.
    numbers: list[NumberExpression] = []
    special: list[SpecialNumberExpression] = []

    for item in analysis.expressions:
        if isinstance(item, MixedNumberRange):
            special.append(item.as_expression())

        elif isinstance(item, MixedNumber):
            numbers.append(item.as_expression())

        elif isinstance(item, SpecialNumberExpression):
            special.append(item)

        else:
            numbers.append(item)

    # Preserve existing passage information and reference exclusions.
    result = replace(
        exclude_references(passage, refs),
        numbers=tuple(numbers),
        special_numbers=tuple(special),
        numerical_analysis=analysis,
        list_markers=markers,
    )

    # Excluded words retain their original positions and phrase boundaries.
    excluded = _overlap_check(
        result.numerical_word_spans + marker_spans
    )

    return replace(
        result,
        words=tuple(
            replace(
                word,
                wording=None,
                content_terms=(),
            )
            if excluded(word.span)
            else word
            for word in result.words
        ),
    )