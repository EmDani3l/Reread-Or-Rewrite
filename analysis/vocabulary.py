"""Frequency and diversity summaries over Phase 3's two prepared term streams."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from .lexical_diversity import DEFAULT_WINDOW_SIZE, MATTRStatistics, calculate_mattr
from .measures import FrequencyUnit, percentage, relative_frequency
from .passage import ProcessedPassage


@dataclass(frozen=True)
class VocabularyEntry:
    term: str
    rank: int
    word_indices: tuple[int, ...]
    original_forms: tuple[tuple[str, int], ...]
    written_word_count: int

    @property
    def frequency(self) -> int:
        return len(self.word_indices)

    def rate(self, unit: FrequencyUnit = "raw") -> int | float | None:
        """Rates always use written words, even for content entries."""
        return relative_frequency(self.frequency, self.written_word_count, unit)


@dataclass(frozen=True)
class ConcentrationStatistics:
    requested_terms: int
    contributing_terms: int
    occurrences: int
    percentage: float | None


@dataclass(frozen=True)
class VocabularyStatistics:
    entries: tuple[VocabularyEntry, ...]
    occurrence_word_indices: tuple[int, ...]
    frequency_distribution: tuple[tuple[int, int], ...]
    hapax_terms: tuple[str, ...]
    dis_legomena_terms: tuple[str, ...]
    mattr: MATTRStatistics

    @property
    def total_terms(self) -> int:
        return len(self.occurrence_word_indices)

    @property
    def distinct_terms(self) -> int:
        return len(self.entries)

    @property
    def highest_frequency(self) -> int | None:
        return self.entries[0].frequency if self.entries else None

    @property
    def hapax_count(self) -> int:
        return len(self.hapax_terms)

    @property
    def dis_legomena_count(self) -> int:
        return len(self.dis_legomena_terms)

    @property
    def terms_used_three_or_more(self) -> int:
        return self.distinct_terms - self.hapax_count - self.dis_legomena_count

    @property
    def distinct_repeated_terms(self) -> int:
        return self.distinct_terms - self.hapax_count

    @property
    def repeated_occurrences(self) -> int:
        """All occurrences of terms that appear at least twice."""
        return self.total_terms - self.hapax_count

    @property
    def additional_occurrences(self) -> int:
        """Occurrences after the first use of each distinct term."""
        return self.total_terms - self.distinct_terms

    @property
    def ttr(self) -> float | None:
        return percentage(self.distinct_terms, self.total_terms)

    @property
    def repetition_rate(self) -> float | None:
        return percentage(self.additional_occurrences, self.total_terms)

    @property
    def repeated_vocabulary_proportion(self) -> float | None:
        return percentage(self.distinct_repeated_terms, self.distinct_terms)

    @property
    def hapax_proportion(self) -> float | None:
        return percentage(self.hapax_count, self.distinct_terms)

    @property
    def dis_legomena_proportion(self) -> float | None:
        return percentage(self.dis_legomena_count, self.distinct_terms)

    def top(self, k: int) -> tuple[VocabularyEntry, ...]:
        if type(k) is not int or k <= 0:
            raise ValueError("The number of ranked terms must be a positive integer.")
        return self.entries[:k]

    def concentration(self, k: int) -> ConcentrationStatistics:
        selected = self.top(k)
        occurrences = sum(entry.frequency for entry in selected)
        return ConcentrationStatistics(
            k, len(selected), occurrences, percentage(occurrences, self.total_terms)
        )

    @property
    def concentrations(self) -> tuple[ConcentrationStatistics, ...]:
        return tuple(self.concentration(k) for k in (1, 5, 10, 20))

    def window_word_indices(self, index: int) -> tuple[int, ...]:
        """Map one zero-based MATTR window back to its contributing written words."""
        if type(index) is not int or not 0 <= index < self.mattr.window_count:
            raise IndexError("MATTR window index out of range.")
        return self.occurrence_word_indices[index:index + self.mattr.window_size]


@dataclass(frozen=True)
class VocabularyViews:
    wording: VocabularyStatistics
    content: VocabularyStatistics


def _summarise(
    occurrences: Iterable[tuple[str, int]], originals: tuple[str, ...], window_size: int
) -> VocabularyStatistics:
    # Keep the source order for sliding windows, independently of the ranked table.
    positions: dict[str, list[int]] = defaultdict(list)
    terms: list[str] = []
    links: list[int] = []
    for term, index in occurrences:
        positions[term].append(index)
        terms.append(term)
        links.append(index)

    ranked = sorted(positions, key=lambda term: (-len(positions[term]), term.casefold(), term))
    entries = []
    for rank, term in enumerate(ranked, start=1):
        indices = tuple(positions[term])
        variants = Counter(originals[i] for i in indices)
        forms = sorted(variants.items(), key=lambda item: (-item[1], item[0].casefold(), item[0]))
        entries.append(VocabularyEntry(term, rank, indices, tuple(forms), len(originals)))

    distribution = Counter(entry.frequency for entry in entries)
    return VocabularyStatistics(
        entries=tuple(entries),
        occurrence_word_indices=tuple(links),
        frequency_distribution=tuple(sorted(distribution.items())),
        hapax_terms=tuple(e.term for e in entries if e.frequency == 1),
        dis_legomena_terms=tuple(e.term for e in entries if e.frequency == 2),
        mattr=calculate_mattr(terms, window_size),
    )


def calculate_vocabulary(
    passage: ProcessedPassage, *, window_size: int = DEFAULT_WINDOW_SIZE
) -> VocabularyViews:
    """Consume existing terms. Original forms always refer to complete written words."""
    originals = tuple(word.span.extract(passage.original_text) for word in passage.words)
    wording = ((w.wording, i) for i, w in enumerate(passage.words) if w.wording is not None)
    content = ((term, i) for i, w in enumerate(passage.words) for term in w.content_terms)
    return VocabularyViews(
        wording=_summarise(wording, originals, window_size),
        content=_summarise(content, originals, window_size),
    )
