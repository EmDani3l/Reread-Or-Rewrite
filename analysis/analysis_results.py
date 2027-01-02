"""In-memory results. Keep the original stage objects and their shared indexes."""

from dataclasses import dataclass, field

from .analysis_failures import AnalysisFailure
from .analysis_version import AnalysisMetadata
from .descriptive import RunStatistics
from .run import ProcessedRun
from .similarity import SimilarityReport
from .validation import Issue


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    """A completed comparison. Omit source-bearing objects from the default repr."""

    preprocessing: ProcessedRun = field(repr=False)
    statistics: RunStatistics = field(repr=False)
    similarity: SimilarityReport = field(repr=False)
    metadata: AnalysisMetadata

    def __post_init__(self) -> None:
        run, stats, report, meta = self.preprocessing, self.statistics, self.similarity, self.metadata
        if not (isinstance(run, ProcessedRun) and isinstance(stats, RunStatistics)
                and isinstance(report, SimilarityReport) and isinstance(meta, AnalysisMetadata)):
            raise TypeError("Expected completed stage results and analysis metadata.")
        n = run.passage_count
        limits = meta.config.limits
        if not run.is_valid or not 2 <= n <= limits.max_passages:
            raise ValueError("A completed analysis requires a valid processed submission.")
        if (run.total_character_count > limits.max_total_characters
                or any(len(p.original_text) > limits.max_characters for p in run.passages)):
            raise ValueError("The submission exceeds its recorded character limits.")
        if stats.passage_count != n or report.passage_count != n or report.pair_count != n * (n - 1) // 2:
            raise ValueError("Inconsistent passage or pair counts.")
        if (meta.similarity is not report.metadata or meta.statistics is not stats.metadata
                or meta.preprocessing is not run.versions):
            raise ValueError("Stage metadata must belong to this comparison.")
        for p, s, inputs in zip(run.passages, stats.passages, report.inputs, strict=True):
            source = s.discovery.source
            if (source.text != p.original_text or inputs.wording.source is not source
                    or inputs.content.source is not source):
                raise ValueError("Mismatched passage order or evidence source.")

    @property
    def passage_count(self) -> int:
        return self.preprocessing.passage_count

    @property
    def pair_count(self) -> int:
        return self.similarity.pair_count

    @property
    def total_word_count(self) -> int:
        return self.preprocessing.total_word_count

    @property
    def total_character_count(self) -> int:
        return self.preprocessing.total_character_count

    @property
    def unique_passage_count(self) -> int:
        return len({p.original_text for p in self.preprocessing.passages})

    @property
    def analysis_version(self) -> str:
        return self.metadata.analysis_version


@dataclass(frozen=True, slots=True)
class AnalysisOutcome:
    """Exactly one of a complete result, validation errors or a processing failure."""

    result: AnalysisResult | None
    errors: tuple[Issue, ...] = ()
    warnings: tuple[Issue, ...] = ()
    failure: AnalysisFailure | None = None

    def __post_init__(self) -> None:
        for issues in (self.errors, self.warnings):
            if not isinstance(issues, tuple) or not all(isinstance(i, Issue) for i in issues):
                raise TypeError("Expected an immutable tuple of validation issues.")
        if self.failure is not None:
            if not isinstance(self.failure, AnalysisFailure):
                raise TypeError("Expected an AnalysisFailure.")
            if self.result is not None or self.errors or self.warnings:
                raise ValueError("A processing failure cannot contain results or validation issues.")
        elif self.result is None:
            if not self.errors:
                raise ValueError("An unsuccessful comparison needs a blocking error.")
        elif not isinstance(self.result, AnalysisResult):
            raise TypeError("Expected a completed AnalysisResult.")
        elif self.errors or self.warnings != self.result.preprocessing.warnings:
            raise ValueError("Outcome issues disagree with the completed analysis.")

    @property
    def is_successful(self) -> bool:
        return self.result is not None

    @property
    def has_errors(self) -> bool:
        return self.has_validation_errors or self.failure is not None

    @property
    def has_validation_errors(self) -> bool:
        return bool(self.errors)

    @property
    def has_failure(self) -> bool:
        return self.failure is not None

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)
