"""Compare distinct terms in one view, preserving the two input orientations."""

from dataclasses import dataclass, field

from .similarity_evidence import EvidenceRow, Group, VocabularyIndex, evidence_page, term_evidence
from .similarity_scores import Reason, SimilarityScore


@dataclass(frozen=True, slots=True)
class VocabularyComparison:
    first: VocabularyIndex = field(repr=False)
    second: VocabularyIndex = field(repr=False)
    shared_count: int
    jaccard: SimilarityScore
    first_coverage: SimilarityScore
    second_coverage: SimilarityScore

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
        return evidence_page(self.first, self.second, group, offset=offset, limit=limit)

    def term(self, key: str) -> EvidenceRow:
        return term_evidence(self.first, self.second, key)

    def reversed(self) -> "VocabularyComparison":
        return VocabularyComparison(self.second, self.first, self.shared_count,
                                    self.jaccard.reversed(), self.second_coverage.reversed(),
                                    self.first_coverage.reversed())


def compare_vocabulary(a: VocabularyIndex, b: VocabularyIndex) -> VocabularyComparison:
    left, right = len(a.entries), len(b.entries)
    if not left or not right:
        reason: Reason
        if not left and not right:
            reason = "no_vocabulary_both"
        elif not left:
            reason = "no_vocabulary_first"
        else:
            reason = "no_vocabulary_second"
        missing = SimilarityScore(None, reason)
        return VocabularyComparison(a, b, 0, missing, missing, missing)

    shared = left if a is b else len(a.entries.keys() & b.entries.keys())
    return VocabularyComparison(a, b, shared, SimilarityScore(shared / (left + right - shared)),
                                SimilarityScore(shared / left), SimilarityScore(shared / right))
