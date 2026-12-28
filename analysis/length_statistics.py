"""Length and structural measurements for an already processed passage."""

from bisect import bisect_left
from dataclasses import dataclass

from .measures import DistributionStatistics, distribution, percentage
from .passage import ProcessedPassage

Bands = tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class LengthStatistics:
    character_count: int
    character_count_without_whitespace: int
    word_lengths: DistributionStatistics
    word_length_bands: Bands
    reference_word_indices: tuple[int, ...]
    average_word_length_excluding_references: float | None

    @property
    def word_count(self) -> int:
        return self.word_lengths.count

    @property
    def average_word_length(self) -> float | None:
        return self.word_lengths.mean


@dataclass(frozen=True)
class SentenceStatistics:
    words_per_sentence: DistributionStatistics
    sentence_length_bands: Bands
    unassigned_word_count: int

    @property
    def sentence_count(self) -> int:
        return self.words_per_sentence.count

    @property
    def average_sentence_length(self) -> float | None:
        return self.words_per_sentence.mean


@dataclass(frozen=True)
class ParagraphStatistics:
    words_per_paragraph: DistributionStatistics
    sentences_per_paragraph: DistributionStatistics
    single_sentence_count: int
    single_sentence_percentage: float | None

    @property
    def paragraph_count(self) -> int:
        return self.words_per_paragraph.count

    @property
    def average_paragraph_length(self) -> float | None:
        return self.words_per_paragraph.mean

    @property
    def average_sentences_per_paragraph(self) -> float | None:
        return self.sentences_per_paragraph.mean


def _bands(summary: DistributionStatistics, limits: tuple[int, ...]) -> Bands:
    """Keep all positive-length display bands, even those with no observations."""
    labels = []
    start = 1
    for end in limits:
        labels.append(f"{start}–{end}")
        start = end + 1
    labels.append(f"{start}+")
    counts = [0] * len(labels)
    for value, frequency in summary.frequencies:
        if value < 1:
            raise ValueError("A written word or recognised sentence must have a positive length.")
        counts[bisect_left(limits, value)] += frequency
    return tuple(zip(labels, counts, strict=True))


def _reference_indices(passage: ProcessedPassage) -> tuple[int, ...]:
    """Each recognised address is one word containing URL or email punctuation."""
    positions = (m.span.start for m in passage.punctuation if m.role in {"url", "email"})
    position = next(positions, None)
    indices = []
    for i, word in enumerate(passage.words):
        while position is not None and position < word.span.start:
            position = next(positions, None)
        if position is None:
            break
        if position < word.span.end:
            indices.append(i)
    return tuple(indices)


def calculate_lengths(passage: ProcessedPassage) -> LengthStatistics:
    """Use original Python string lengths, including punctuation inside written words."""
    text = passage.original_text
    lengths = distribution(w.span.end - w.span.start for w in passage.words)
    references = _reference_indices(passage)
    remaining = lengths.count - len(references)
    characters = sum(lengths.values) - sum(lengths.values[i] for i in references)
    return LengthStatistics(
        character_count=len(text),
        character_count_without_whitespace=sum(not c.isspace() for c in text),
        word_lengths=lengths,
        word_length_bands=_bands(lengths, (3, 6, 9, 12)),
        reference_word_indices=references,
        average_word_length_excluding_references=characters / remaining if remaining else None,
    )


def _sentence_counts(passage: ProcessedPassage) -> tuple[int, ...]:
    """Assign each sentence once, including paragraphs with no eligible sentences."""
    counts = [0] * len(passage.paragraphs)
    i = 0
    for sentence in passage.sentences:
        while i < len(counts) and passage.paragraphs[i].end <= sentence.start:
            i += 1
        if (i == len(counts) or sentence.start < passage.paragraphs[i].start
                or sentence.end > passage.paragraphs[i].end):
            raise ValueError("A sentence must lie inside one paragraph.")
        counts[i] += 1
    return tuple(counts)


def calculate_structure(
    passage: ProcessedPassage,
) -> tuple[SentenceStatistics, ParagraphStatistics]:
    """Count written words once via the existing Phase 3.6A alignments."""
    if len(passage.alignments) != passage.word_count:
        raise ValueError("Expected one alignment per written word.")
    sentence_lengths = [0] * len(passage.sentences)
    paragraph_lengths = [0] * len(passage.paragraphs)
    unassigned = 0
    for index, link in enumerate(passage.alignments):
        if link.word_index != index:
            raise ValueError("Unexpected alignment order.")
        s, p = link.sentence_index, link.paragraph_index
        if s is None:
            unassigned += 1
        elif 0 <= s < len(sentence_lengths):
            sentence_lengths[s] += 1
        else:
            raise ValueError("Invalid sentence index.")
        if p is None or not 0 <= p < len(paragraph_lengths):
            raise ValueError("Invalid paragraph index.")
        paragraph_lengths[p] += 1

    sentences = distribution(sentence_lengths)
    counts = _sentence_counts(passage)
    singles = counts.count(1)
    return (
        SentenceStatistics(
            words_per_sentence=sentences,
            sentence_length_bands=_bands(sentences, (5, 10, 20, 30)),
            unassigned_word_count=unassigned,
        ),
        ParagraphStatistics(
            words_per_paragraph=distribution(paragraph_lengths),
            sentences_per_paragraph=distribution(counts),
            single_sentence_count=singles,
            single_sentence_percentage=percentage(singles, len(counts)),
        ),
    )
