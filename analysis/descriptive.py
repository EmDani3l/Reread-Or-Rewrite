"""Phase 4 statistics API. Reuse preprocessing without running a model or database."""

from dataclasses import dataclass

from .length_statistics import (
    LengthStatistics, ParagraphStatistics, SentenceStatistics,
    calculate_lengths, calculate_structure,
)
from .lexical_diversity import DEFAULT_WINDOW_SIZE
from .numerical_statistics import NumericalStatistics, calculate_numerical
from .passage import ProcessedPassage
from .punctuation_statistics import PunctuationStatistics, calculate_punctuation
from .run import ProcessedRun
from .vocabulary import VocabularyViews, calculate_vocabulary
from .writing_habits import (
    FormattingStatistics, SpellingStatistics, WritingHabitStatistics, calculate_writing_habits,
)


@dataclass(frozen=True)
class PassageStatistics:
    lengths: LengthStatistics
    sentences: SentenceStatistics
    paragraphs: ParagraphStatistics
    vocabulary: VocabularyViews
    writing_habits: WritingHabitStatistics
    formatting: FormattingStatistics
    numerical: NumericalStatistics
    spelling: SpellingStatistics
    punctuation: PunctuationStatistics


@dataclass(frozen=True)
class RunStatistics:
    passages: tuple[PassageStatistics, ...]

    @property
    def passage_count(self) -> int:
        return len(self.passages)


def calculate_passage_statistics(
    passage: ProcessedPassage, *, window_size: int = DEFAULT_WINDOW_SIZE
) -> PassageStatistics:
    """Result indices correspond to the original words, sentences and paragraphs."""
    sentences, paragraphs = calculate_structure(passage)
    lengths = calculate_lengths(passage)
    habits, formatting, spelling = calculate_writing_habits(passage, lengths.reference_word_indices)
    return PassageStatistics(
        lengths=lengths,
        sentences=sentences,
        paragraphs=paragraphs,
        vocabulary=calculate_vocabulary(passage, window_size=window_size),
        writing_habits=habits,
        formatting=formatting,
        numerical=calculate_numerical(passage),
        spelling=spelling,
        punctuation=calculate_punctuation(passage),
    )


def calculate_run_statistics(
    run: ProcessedRun, *, window_size: int = DEFAULT_WINDOW_SIZE
) -> RunStatistics:
    """Preserve all positions while reusing statistics for shared passage objects."""
    if not run.is_valid:
        raise ValueError("A valid processed run is required for statistics.")
    cache: dict[int, PassageStatistics] = {}
    results = []
    for passage in run.passages:
        key = id(passage)
        if key not in cache:
            cache[key] = calculate_passage_statistics(passage, window_size=window_size)
        results.append(cache[key])
    return RunStatistics(tuple(results))
