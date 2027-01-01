"""Rows are sources. Columns are targets. Each pair fills two cells."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .pairwise import check_position
from .similarity_scores import SimilarityScore

if TYPE_CHECKING:
    from .similarity import SimilarityReport

Metric = Literal["wording_jaccard", "content_jaccard", "wording_coverage", "content_coverage",
                 "wording_cosine", "content_cosine"]
METRICS: tuple[Metric, ...] = ("wording_jaccard", "content_jaccard",
                              "wording_coverage", "content_coverage",
                              "wording_cosine", "content_cosine")


@dataclass(frozen=True, slots=True)
class SimilarityMatrix:
    metric: Metric
    scores: tuple[tuple[SimilarityScore, ...], ...]

    def cell(self, row: int, column: int) -> SimilarityScore:
        check_position(row, len(self.scores))
        check_position(column, len(self.scores))
        return self.scores[row][column]

    @property
    def values(self) -> tuple[tuple[float | None, ...], ...]:
        return tuple(tuple(s.value for s in row) for row in self.scores)

    @property
    def percentages(self) -> tuple[tuple[float | None, ...], ...]:
        return tuple(tuple(s.percentage for s in row) for row in self.scores)


def build_matrix(report: SimilarityReport, metric: Metric) -> SimilarityMatrix:
    if metric not in METRICS:
        raise ValueError("Unknown similarity metric.")
    wording = metric.startswith("wording_")
    coverage = metric.endswith("_coverage")
    cells: dict[tuple[int, int], SimilarityScore] = {}
    for i, inputs in enumerate(report.inputs):
        view = inputs.wording if wording else inputs.content
        cells[i, i] = (SimilarityScore(1.0) if view.entries
                       else SimilarityScore(None, "no_vocabulary_both"))
    for comparison in report.pairs:
        i, j = comparison.positions.first, comparison.positions.second
        result = comparison.wording if wording else comparison.content
        symmetric = result.cosine if metric.endswith("_cosine") else result.jaccard
        cells[i, j] = result.first_coverage if coverage else symmetric
        back = result.second_coverage if coverage else symmetric
        cells[j, i] = back.reversed()
    positions = range(report.passage_count)
    return SimilarityMatrix(metric, tuple(tuple(cells[i, j] for j in positions) for i in positions))
