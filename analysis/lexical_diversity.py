"""Moving-average type-token ratio using a sliding window of eligible terms."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

DEFAULT_WINDOW_SIZE = 25


@dataclass(frozen=True)
class MATTRStatistics:
    window_size: int
    values: tuple[float, ...]
    mean: float | None
    minimum: float | None
    maximum: float | None

    @property
    def window_count(self) -> int:
        return len(self.values)


def calculate_mattr(
    terms: Sequence[str], window_size: int = DEFAULT_WINDOW_SIZE
) -> MATTRStatistics:
    """Window i covers terms[i:i+window_size]. Each value is a percentage."""
    if isinstance(terms, str):
        raise TypeError("Pass a sequence of terms instead of a single string.")
    if type(window_size) is not int or window_size < 1:
        raise ValueError("The MATTR window size must be a positive integer.")
    if len(terms) < window_size:
        return MATTRStatistics(window_size, (), None, None, None)

    counts = Counter(terms[:window_size])
    values = [len(counts) * 100 / window_size]
    for end in range(window_size, len(terms)):
        outgoing = terms[end - window_size]
        counts[outgoing] -= 1
        if not counts[outgoing]:
            del counts[outgoing]
        counts[terms[end]] += 1
        values.append(len(counts) * 100 / window_size)

    return MATTRStatistics(window_size, tuple(values), fmean(values), min(values), max(values))
