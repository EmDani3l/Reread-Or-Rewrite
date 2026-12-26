"""Span checks shared by special numerical format recognisers."""

from collections.abc import Iterable

from .passage import TextSpan


def spans_overlap(left: TextSpan, right: TextSpan) -> bool:
    """Return True when the two spans share at least one character."""
    return max(left.start, right.start) < min(left.end, right.end)


def overlaps_any(candidate: TextSpan, spans: Iterable[TextSpan]) -> bool:
    """Return True as soon as the candidate overlaps any supplied span."""
    return any(spans_overlap(candidate, span) for span in spans)