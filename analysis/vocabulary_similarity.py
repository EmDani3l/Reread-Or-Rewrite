"""Compare distinct terms and raw frequencies in one view, preserving the two input orientations."""

from dataclasses import dataclass, field

from .cosine import CosineSummary, sparse_overlap
from .frequency_comparison import FrequencyQuery, frequency_page
from .similarity_evidence import EvidenceRow, Group, VocabularyIndex, evidence_page, term_evidence
from .similarity_scores import SimilarityScore


@dataclass(frozen=True, slots=True)
class VocabularyComparison:
    first: VocabularyIndex = field(repr=False)
    second: VocabularyIndex = field(repr=False)
    shared_count: int
    jaccard: SimilarityScore
    first_coverage: SimilarityScore
    second_coverage: SimilarityScore
    frequency_summary: CosineSummary

    @property
    def cosine(self) -> SimilarityScore:
        return self.frequency_summary.score

    @property
    def dot_product(self) -> int:
        return self.frequency_summary.dot_product

    @property
    def first_magnitude(self) -> float:
        return self.first.magnitude

    @property
    def second_magnitude(self) -> float:
        return self.second.magnitude

    @property
    def first_count(self) -> int:
        return len(self.first.entries)

    @property
    def second_count(self) -> int:
        return len(self.second.entries)

    @property
    def union_count(self) -> int:
        return self.first_count + self.second_count - self.shared_count

    @property
    def first_only_count(self) -> int:
        return self.first_count - self.shared_count

    @property
    def second_only_count(self) -> int:
        return self.second_count - self.shared_count

    def evidence(self, group: Group = "shared", *, offset: int = 0,
                 limit: int = 25) -> tuple[EvidenceRow, ...]:
        return evidence_page(self.first, self.second, group, offset=offset, limit=limit,
                             summary=self.frequency_summary)

    def frequencies(self, query: FrequencyQuery = FrequencyQuery()) -> tuple[EvidenceRow, ...]:
        return frequency_page(self.first, self.second, self.frequency_summary, query)

    def term(self, key: str) -> EvidenceRow:
        return term_evidence(self.first, self.second, key, summary=self.frequency_summary)

    def reversed(self) -> "VocabularyComparison":
        return VocabularyComparison(self.second, self.first, self.shared_count,
                                    self.jaccard.reversed(), self.second_coverage.reversed(),
                                    self.first_coverage.reversed(), self.frequency_summary.reversed())


def compare_vocabulary(a: VocabularyIndex, b: VocabularyIndex) -> VocabularyComparison:
    left, right = len(a.entries), len(b.entries)
    shared, summary = sparse_overlap(a, b)
    if not left or not right:
        missing = summary.score
        return VocabularyComparison(a, b, 0, missing, missing, missing, summary)
    return VocabularyComparison(a, b, shared, SimilarityScore(shared / (left + right - shared)),
                                SimilarityScore(shared / left), SimilarityScore(shared / right), summary)
