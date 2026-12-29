"""Passage and run statistics API. Reuse preprocessing without running a model or database."""

from dataclasses import dataclass
from typing import Literal

from .length_statistics import (
    LengthStatistics, ParagraphStatistics, SentenceStatistics,
    calculate_lengths, calculate_structure,
)
from .lexical_diversity import DEFAULT_WINDOW_SIZE
from .linguistic_statistics import GrammarStatistics, calculate_grammar
from .numerical_statistics import NumericalStatistics, calculate_numerical
from .passage import ProcessedPassage
from .phrase_statistics import ComparisonRow, PhraseStatistics, calculate_phrases, comparison_rows
from .punctuation_statistics import PunctuationStatistics, calculate_punctuation
from .run import ProcessedRun
from .statistics_consistency import check_passage_statistics, check_run_statistics
from .statistics_version import StatisticsMetadata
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
    grammar: GrammarStatistics
    phrases: PhraseStatistics
    metadata: StatisticsMetadata = StatisticsMetadata()


@dataclass(frozen=True)
class RunStatistics:
    passages: tuple[PassageStatistics, ...]
    metadata: StatisticsMetadata = StatisticsMetadata()

    @property
    def passage_count(self) -> int:
        return len(self.passages)

    def phrase_rows(self, kind: Literal["fixed", "patterns"] = "fixed", *,
                    include_unused: bool = False) -> tuple[ComparisonRow, ...]:
        return comparison_rows((s.phrases for s in self.passages), kind, include_unused=include_unused)


class StatisticsError(RuntimeError):
    """The public message omits the original passage and the underlying exception."""

    def __init__(self, passage_number: int) -> None:
        self.passage_number = passage_number
        super().__init__(f"Could not calculate statistics for Text {passage_number}.")


def calculate_passage_statistics(
    passage: ProcessedPassage, *, window_size: int = DEFAULT_WINDOW_SIZE, check: bool = False
) -> PassageStatistics:
    """Result indices correspond to the original words, sentences and paragraphs."""
    metadata = StatisticsMetadata.for_passage(passage, window_size)
    sentences, paragraphs = calculate_structure(passage)
    lengths = calculate_lengths(passage)
    habits, formatting, spelling = calculate_writing_habits(passage, lengths.reference_word_indices)
    grammar = calculate_grammar(passage, lengths.reference_word_indices)
    numerical = calculate_numerical(passage)
    result = PassageStatistics(
        lengths=lengths,
        sentences=sentences,
        paragraphs=paragraphs,
        vocabulary=calculate_vocabulary(passage, window_size=window_size),
        writing_habits=habits,
        formatting=formatting,
        numerical=numerical,
        spelling=spelling,
        punctuation=calculate_punctuation(passage),
        grammar=grammar,
        phrases=calculate_phrases(passage, grammar, lengths.reference_word_indices,
                                  numerical.numerical_word_indices),
        metadata=metadata,
    )
    if check:
        check_passage_statistics(passage, result)
    return result


def calculate_run_statistics(
    run: ProcessedRun, *, window_size: int = DEFAULT_WINDOW_SIZE, check: bool = False
) -> RunStatistics:
    """Preserve all positions while reusing statistics for shared passage objects."""
    if not run.is_valid:
        raise ValueError("A valid processed run is required for statistics.")
    metadata = StatisticsMetadata(window_size, run.versions)
    cache: dict[int, PassageStatistics] = {}
    results = []
    for number, passage in enumerate(run.passages, start=1):
        key = id(passage)
        if key not in cache:
            try:
                cache[key] = calculate_passage_statistics(passage, window_size=window_size)
            except Exception as exc:
                raise StatisticsError(number) from exc
        results.append(cache[key])
    report = RunStatistics(tuple(results), metadata)
    if check:
        check_run_statistics(run, report)
    return report
