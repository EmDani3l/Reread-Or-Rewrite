"""Pair identity follows submission order. Labels and source text are irrelevant."""

from dataclasses import dataclass
from itertools import combinations

from .validation import DEFAULT_LIMITS


def check_position(index: int, size: int) -> None:
    if type(index) is not int or not 0 <= index < size:
        raise ValueError("Expected a zero-based passage index within the report.")


@dataclass(frozen=True, slots=True)
class PassagePair:
    first: int
    second: int

    def __post_init__(self) -> None:
        for i in (self.first, self.second):
            if type(i) is not int or i < 0:
                raise ValueError("Passage indices must be nonnegative integers.")
        if self.first == self.second:
            raise ValueError("Select two different passage positions.")

    def reversed(self) -> "PassagePair":
        return PassagePair(self.second, self.first)


def passage_pairs(size: int) -> tuple[PassagePair, ...]:
    if type(size) is not int or not 2 <= size <= DEFAULT_LIMITS.max_passages:
        raise ValueError("Passage count outside the supported comparison range.")
    return tuple(PassagePair(i, j) for i, j in combinations(range(size), 2))
