"""Shared descriptive calculations. Round only at the display boundary."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import mean, median, pstdev
from typing import Literal

FrequencyUnit = Literal["raw", 10, 25]


def _check_count(value: int) -> None:
    if type(value) is not int:
        raise TypeError("Counts must be integers.")
    if value < 0:
        raise ValueError("Counts cannot be negative.")


def relative_frequency(
    count: int, word_count: int, unit: FrequencyUnit = "raw"
) -> int | float | None:
    """Scale an occurrence count by the total number of written words."""
    _check_count(count)
    _check_count(word_count)
    if unit == "raw":
        return count
    if type(unit) is not int or unit not in (10, 25):
        raise ValueError("Choose 'raw', 10 or 25.")
    return count * unit / word_count if word_count else None


def percentage(part: int, total: int) -> float | None:
    """Return a share on a 0–100 scale. An empty population has no share."""
    _check_count(part)
    _check_count(total)
    if not total:
        return None
    if part > total:
        raise ValueError("A part cannot exceed its total.")
    return part * 100 / total


def format_metric(value: int | float | None, *, percent: bool = False) -> str:
    """Keep counts integral. Float results and percentages display two decimals."""
    if value is None:
        return "N/A"
    if percent:
        return f"{value:.2f}%"
    return str(value) if isinstance(value, int) else f"{value:.2f}"


@dataclass(frozen=True)
class DistributionStatistics:
    """Non-negative observations in original order, plus sorted (value, count) pairs."""

    values: tuple[int, ...]
    frequencies: tuple[tuple[int, int], ...]
    minimum: int | None
    maximum: int | None
    mean: float | None
    median: float | None
    standard_deviation: float | None

    @property
    def count(self) -> int:
        return len(self.values)


def distribution(observations: Iterable[int]) -> DistributionStatistics:
    """Summarise a complete population, including any genuine zero observations."""
    values = tuple(observations)
    if not values:
        return DistributionStatistics((), (), None, None, None, None, None)
    for value in values:
        _check_count(value)
    frequencies = tuple(sorted(Counter(values).items()))
    return DistributionStatistics(
        values=values,
        frequencies=frequencies,
        minimum=frequencies[0][0],
        maximum=frequencies[-1][0],
        mean=float(mean(values)),
        median=float(median(values)),
        standard_deviation=pstdev(values),
    )
