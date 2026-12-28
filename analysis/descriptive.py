"""Phase 4 statistics API. No model execution, database access or text parsing."""

from dataclasses import dataclass

from .length_statistics import (
    LengthStatistics, ParagraphStatistics, SentenceStatistics,
    calculate_lengths, calculate_structure,
)
from .passage import ProcessedPassage
from .run import ProcessedRun


@dataclass(frozen=True)
class PassageStatistics:
    lengths: LengthStatistics
    sentences: SentenceStatistics
    paragraphs: ParagraphStatistics


@dataclass(frozen=True)
class RunStatistics:
    passages: tuple[PassageStatistics, ...]

    @property
    def passage_count(self) -> int:
        return len(self.passages)


def calculate_passage_statistics(passage: ProcessedPassage) -> PassageStatistics:
    """Result indices correspond to the original words, sentences and paragraphs."""
    sentences, paragraphs = calculate_structure(passage)
    return PassageStatistics(calculate_lengths(passage), sentences, paragraphs)


def calculate_run_statistics(run: ProcessedRun) -> RunStatistics:
    """Preserve all positions while reusing statistics for shared passage objects."""
    if not run.is_valid:
        raise ValueError("A valid processed run is required for statistics.")
    cache: dict[int, PassageStatistics] = {}
    results = []
    for passage in run.passages:
        key = id(passage)
        if key not in cache:
            cache[key] = calculate_passage_statistics(passage)
        results.append(cache[key])
    return RunStatistics(tuple(results))
