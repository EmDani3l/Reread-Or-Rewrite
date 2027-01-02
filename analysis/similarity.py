"""Public similarity entry point. Consume a completed Phase 5 statistics report."""

from dataclasses import dataclass, field, replace

from .descriptive import RunStatistics
from .failure_context import operation
from .ngrams import View
from .pairwise import PassagePair, check_position, passage_pairs
from .phrase_similarity import PairPhrases, PhraseScorer
from .similarity_evidence import ComparisonInputs
from .similarity_matrix import (
    Metric, PhraseMatrix, PhraseMetric, SimilarityMatrix, build_matrix, build_phrase_matrix,
)
from .similarity_timing import stage
from .similarity_version import SimilarityMetadata
from .statistics_version import StatisticsMetadata
from .vocabulary_similarity import VocabularyComparison, compare_vocabulary


@dataclass(frozen=True, slots=True)
class PairwiseComparison:
    positions: PassagePair
    wording: VocabularyComparison
    content: VocabularyComparison
    phrases: PairPhrases

    def reversed(self) -> "PairwiseComparison":
        return PairwiseComparison(self.positions.reversed(), self.wording.reversed(),
                                  self.content.reversed(), self.phrases.reversed())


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

    def phrase_matrix(self, n: int, view: View = "wording", metric: PhraseMetric = "jaccard") -> PhraseMatrix:
        return build_phrase_matrix(self, n, view, metric)


def calculate_similarity(statistics: RunStatistics, *, check: bool = False) -> SimilarityReport:
    """Score both vocabulary views and the configured phrase indexes for every pair."""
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
            with stage("VocabIndex"):
                cache[key] = ComparisonInputs.build(passage)
        inputs.append(cache[key])
    discovery = statistics.discovery
    if (discovery.config != metadata.discovery or len(discovery.passages) != len(inputs)
            or any(p.discovery is not d or d.config != discovery.config
                   for p, d in zip(statistics.passages, discovery.passages, strict=True))):
        raise ValueError("Phrase discovery does not match the supplied passages.")
    phrases = PhraseScorer(discovery)
    results = []
    for pair in positions:
        a, b = inputs[pair.first], inputs[pair.second]
        with stage("VocabScore"):
            wording = compare_vocabulary(a.wording, b.wording)
            content = compare_vocabulary(a.content, b.content)
        with stage("PhraseScore"):
            sequences = phrases.pair(pair.first, pair.second)
        results.append(PairwiseComparison(pair, wording, content, sequences))
    report = SimilarityReport(tuple(inputs), tuple(results), SimilarityMetadata(metadata))
    if check:
        from .similarity_consistency import check_similarity
        with operation("consistency"):
            check_similarity(statistics, report)
    return report
