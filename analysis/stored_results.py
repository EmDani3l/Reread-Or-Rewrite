"""Immutable views of saved measurements. Historical versions belong to the record."""

from dataclasses import dataclass, field
from typing import Literal

from .analysis_config import AnalysisConfig
from .descriptive import RunStatistics
from .passage import TextSpan
from .phrase_statistics import ComparisonRow
from .similarity import SimilarityReport
from .similarity_version import SimilarityMetadata
from .statistics_version import StatisticsMetadata
from .validation import Issue
from .version import PreprocessingVersions

SCHEMA_VERSION = 1


class SerialisationError(ValueError):
    """A comparison could not be saved."""


class DeserialisationError(ValueError):
    """Stored data could not be read."""


class UnsupportedSchemaError(DeserialisationError):
    """No reader is available for the requested schema."""


class SourceMismatchError(DeserialisationError):
    """The supplied original passages disagree with the record."""


@dataclass(frozen=True, slots=True)
class StoredMetadata:
    config: AnalysisConfig
    similarity: SimilarityMetadata
    analysis_version: str

    @property
    def statistics(self) -> StatisticsMetadata:
        return self.similarity.statistics

    @property
    def preprocessing(self) -> PreprocessingVersions:
        versions = self.statistics.preprocessing
        if versions is None:
            raise DeserialisationError("Missing preprocessing versions.")
        return versions

    @property
    def preprocessing_version(self) -> str:
        return self.preprocessing.preprocessing

    @property
    def statistics_version(self) -> str:
        return self.statistics.statistics_version

    @property
    def similarity_version(self) -> str:
        return self.similarity.similarity_version


@dataclass(frozen=True, slots=True)
class StoredPassage:
    original_text: str = field(repr=False)
    sentences: tuple[TextSpan, ...]
    paragraphs: tuple[TextSpan, ...]
    word_spans: tuple[TextSpan, ...]

    @property
    def word_count(self) -> int:
        return len(self.word_spans)


@dataclass(frozen=True)
class StoredStatistics(RunStatistics):
    def phrase_rows(self, kind: Literal["fixed", "patterns"] = "fixed", *,
                    include_unused: bool = False) -> tuple[ComparisonRow, ...]:
        """Use stored labels and catalogue order, even after a catalogue update."""
        if kind not in ("fixed", "patterns"):
            raise ValueError("Expected fixed or patterns.")
        tables = [getattr(s.phrases, kind).entries for s in self.passages]
        return tuple(ComparisonRow(row[0].key, row[0].category, row[0].label, row)
                     for row in zip(*tables, strict=True)
                     if include_unused or any(cell.count for cell in row))


@dataclass(frozen=True, slots=True)
class StoredAnalysisResult:
    passages: tuple[StoredPassage, ...] = field(repr=False)
    statistics: StoredStatistics = field(repr=False)
    similarity: SimilarityReport = field(repr=False)
    metadata: StoredMetadata
    warnings: tuple[Issue, ...] = field(repr=False)
    schema_version: int = field(default=SCHEMA_VERSION, init=False)

    @property
    def analysis_version(self) -> str:
        return self.metadata.analysis_version

    @property
    def texts(self) -> tuple[str, ...]:
        return tuple(p.original_text for p in self.passages)

    @property
    def passage_count(self) -> int:
        return len(self.passages)

    @property
    def unique_passage_count(self) -> int:
        return len(set(self.texts))

    @property
    def pair_count(self) -> int:
        return self.similarity.pair_count

    @property
    def total_character_count(self) -> int:
        return sum(map(len, self.texts))

    @property
    def total_word_count(self) -> int:
        return sum(p.word_count for p in self.passages)
