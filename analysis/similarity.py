"""Public similarity entry point. Consume a completed Phase 5 statistics report."""

from dataclasses import dataclass, field, replace

from .descriptive import RunStatistics
from .pairwise import PassagePair, check_position, passage_pairs
from .similarity_evidence import ComparisonInputs
from .similarity_matrix import Metric, SimilarityMatrix, build_matrix
from .similarity_version import SimilarityMetadata
from .statistics_version import StatisticsMetadata
from .vocabulary_similarity import VocabularyComparison, compare_vocabulary


@dataclass(frozen=True, slots=True)
class PairwiseComparison:
    positions: PassagePair
    wording: VocabularyComparison
    content: VocabularyComparison

    def reversed(self) -> "PairwiseComparison":
        return PairwiseComparison(self.positions.reversed(), self.wording.reversed(),
                                  self.content.reversed())


@dataclass(frozen=True, slots=True)
class SimilarityReport:
    inputs: tuple[ComparisonInputs, ...] = field(repr=False)
    pairs: tuple[PairwiseComparison, ...]
    metadata: SimilarityMetadata

    @property
    def passage_count(self) -> int:
        return len(self.inputs)

    @property
    def pair_count(self) -> int:
        return len(self.pairs)

    def pair(self, first: int, second: int) -> PairwiseComparison:
        check_position(first, self.passage_count)
        check_position(second, self.passage_count)
        requested = PassagePair(first, second)
        canonical = requested if first < second else requested.reversed()
        for item in self.pairs:
            if item.positions == canonical:
                return item if first < second else item.reversed()
        raise ValueError("Comparison missing from the report.")

    def matrix(self, metric: Metric) -> SimilarityMatrix:
        return build_matrix(self, metric)


def calculate_similarity(statistics: RunStatistics, *, check: bool = False) -> SimilarityReport:
    """Prepare two lookups per distinct result and score every unique pair once."""
    if not isinstance(statistics, RunStatistics):
        raise TypeError("Expected a completed RunStatistics report.")
    positions = passage_pairs(statistics.passage_count)
    metadata = statistics.metadata
    if metadata != StatisticsMetadata(metadata.window_size, metadata.preprocessing,
                                      discovery=metadata.discovery):
        raise ValueError("Incompatible statistics version.")
    cache: dict[int, ComparisonInputs] = {}
    inputs = []
    for passage in statistics.passages:
        local = passage.metadata
        # Hand-labelled fixtures may lack preprocessing versions.
        if local.preprocessing is None:
            local = replace(local, preprocessing=metadata.preprocessing)
        if local != metadata:
            raise ValueError("Inconsistent passage statistics settings.")
        key = id(passage)
        if key not in cache:
            cache[key] = ComparisonInputs.build(passage)
        inputs.append(cache[key])
    results = []
    for pair in positions:
        a, b = inputs[pair.first], inputs[pair.second]
        results.append(PairwiseComparison(pair, compare_vocabulary(a.wording, b.wording),
                                          compare_vocabulary(a.content, b.content)))
    report = SimilarityReport(tuple(inputs), tuple(results), SimilarityMetadata(metadata))
    if check:
        from .similarity_consistency import check_similarity
        check_similarity(statistics, report)
    return report
