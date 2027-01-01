"""Sparse, unweighted cosine statistics for vocabulary and phrase comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import TYPE_CHECKING, Protocol

from .similarity_scores import SimilarityScore

if TYPE_CHECKING:
    from .similarity_evidence import VocabularyIndex


@dataclass(frozen=True, slots=True)
class CosineSummary:
    dot_product: int
    score: SimilarityScore

    def reversed(self) -> CosineSummary:
        return CosineSummary(self.dot_product, self.score.reversed())

    def contribution(self, product: int) -> float | None:
        """Fraction of a full unit of cosine. Avoid a second division by the norms."""
        if self.score.value is None:
            return None
        if not self.dot_product:
            return 0.0
        return self.score.value * (product / self.dot_product)

    def points(self, product: int) -> float | None:
        value = self.contribution(product)
        return None if value is None else 100 * value

    def share(self, product: int) -> float | None:
        return 100 * product / self.dot_product if self.dot_product else None


def sparse_overlap(a: VocabularyIndex, b: VocabularyIndex) -> tuple[int, CosineSummary]:
    """Compute intersection size and integer dot product in the same traversal."""
    left, right = a.entries, b.entries
    if not left or not right:
        if not left and not right:
            missing = SimilarityScore(None, "no_vocabulary_both")
        elif not left:
            missing = SimilarityScore(None, "no_vocabulary_first")
        else:
            missing = SimilarityScore(None, "no_vocabulary_second")
        return 0, CosineSummary(0, missing)
    if a is b:
        return len(left), CosineSummary(a.squared_magnitude, SimilarityScore(1.0))

    if len(left) > len(right):
        left, right = right, left
    shared = dot = 0
    for key, entry in left.items():
        other = right.get(key)
        if other is not None:
            shared += 1
            dot += entry.frequency * other.frequency

    return shared, cosine_summary(dot, a, b)


class Magnitude(Protocol):
    @property
    def squared_magnitude(self) -> int: ...

    @property
    def magnitude(self) -> float: ...


def cosine_summary(dot: int, a: Magnitude, b: Magnitude) -> CosineSummary:
    """Combine a nonempty pair's exact dot product with its cached norms."""
    # Test proportionality exactly before using floating-point magnitudes.
    bound = a.squared_magnitude * b.squared_magnitude
    if dot * dot > bound:
        raise ValueError("Frequency product exceeds its mathematical bound.")
    if dot * dot == bound:
        value = 1.0
    else:
        value = dot / (a.magnitude * b.magnitude)
        if value > 1.0 and isclose(value, 1.0, rel_tol=1e-15):
            value = 1.0
    return CosineSummary(dot, SimilarityScore(value))
