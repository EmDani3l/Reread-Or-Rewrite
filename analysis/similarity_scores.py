"""Unrounded scores and machine-readable missing input reasons."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal, get_args

Reason = Literal["no_vocabulary_first", "no_vocabulary_second", "no_vocabulary_both",
                 "no_ngrams_first", "no_ngrams_second", "no_ngrams_both"]
_REASONS = get_args(Reason)


@dataclass(frozen=True, slots=True)
class SimilarityScore:
    value: float | None
    reason: Reason | None = None

    def __post_init__(self) -> None:
        if self.value is None:
            if self.reason not in _REASONS:
                raise ValueError("An unavailable score needs a valid reason.")
        elif (self.reason is not None or type(self.value) not in (float, int)
              or not 0 <= self.value <= 1 or not isfinite(self.value)):
            raise ValueError("An available score must be a finite fraction from zero to one.")

    @property
    def available(self) -> bool:
        return self.value is not None

    @property
    def percentage(self) -> float | None:
        return None if self.value is None else 100 * self.value

    def reversed(self) -> "SimilarityScore":
        if self.reason == "no_vocabulary_first":
            return SimilarityScore(None, "no_vocabulary_second")
        if self.reason == "no_vocabulary_second":
            return SimilarityScore(None, "no_vocabulary_first")
        if self.reason == "no_ngrams_first":
            return SimilarityScore(None, "no_ngrams_second")
        if self.reason == "no_ngrams_second":
            return SimilarityScore(None, "no_ngrams_first")
        return self
