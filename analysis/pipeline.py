"""Public plain-text comparison API. No Django, persistence or presentation state."""

from typing import cast

from .analysis_config import DEFAULT_CONFIG, AnalysisConfig
from .analysis_failures import describe_failure
from .analysis_results import AnalysisOutcome, AnalysisResult
from .analysis_version import AnalysisMetadata
from .descriptive import StatisticsError, calculate_run_statistics
from .failure_context import Stage, capture_location, failed_location
from .pipeline_consistency import check_pipeline
from .run import PreprocessingError, prepare_run
from .similarity import calculate_similarity


def compare(texts: object, *, config: AnalysisConfig = DEFAULT_CONFIG,
            check: bool = False) -> AnalysisOutcome:
    """Return validation issues or a result. Raise processing errors for debugging."""
    return _execute(texts, config, check, safe=False)


def safe_compare(texts: object, *, config: AnalysisConfig = DEFAULT_CONFIG,
                 check: bool = False) -> AnalysisOutcome:
    """Convert processing failures to safe outcomes. Invalid API options still raise."""
    return _execute(texts, config, check, safe=True)


def _execute(texts: object, config: AnalysisConfig, check: bool, *, safe: bool) -> AnalysisOutcome:
    if not isinstance(config, AnalysisConfig):
        raise TypeError("Expected an AnalysisConfig.")
    if type(check) is not bool:
        raise TypeError("check must be a boolean.")

    with capture_location(safe):
        stage: Stage = "validation"
        try:
            submitted = tuple(texts) if isinstance(texts, list) else texts
            stage = "preprocessing"
            run = prepare_run(submitted, limits=config.limits, check=check)
            if not run.is_valid:
                return AnalysisOutcome(None, errors=run.errors, warnings=run.warnings)

            stage = "statistics"
            statistics = calculate_run_statistics(
                run, window_size=config.window_size, discovery=config.discovery, check=check)
            stage = "similarity"
            similarity = calculate_similarity(statistics, check=check)

            stage = "assembly"
            metadata = AnalysisMetadata(config, similarity.metadata)
            result = AnalysisResult(run, statistics, similarity, metadata)
            if check:
                stage = "consistency"
                check_pipeline(result, cast(tuple[str, ...], submitted), config=config)
                stage = "assembly"
            return AnalysisOutcome(result, warnings=run.warnings)

        except Exception as exc:
            if not safe:
                raise
            number = None
            if ((stage == "preprocessing" and isinstance(exc, PreprocessingError))
                    or (stage == "statistics" and isinstance(exc, StatisticsError))):
                number = exc.passage_number
            failure = describe_failure(exc, failed_location(), stage, number)
            return AnalysisOutcome(None, failure=failure)
