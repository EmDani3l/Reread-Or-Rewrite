"""Public plain-text comparison API. No Django, persistence or presentation state."""

from typing import cast

from .analysis_config import DEFAULT_CONFIG, AnalysisConfig
from .analysis_results import AnalysisOutcome, AnalysisResult
from .analysis_version import AnalysisMetadata
from .descriptive import calculate_run_statistics
from .pipeline_consistency import check_pipeline
from .run import prepare_run
from .similarity import calculate_similarity


def compare(texts: object, *, config: AnalysisConfig = DEFAULT_CONFIG,
            check: bool = False) -> AnalysisOutcome:
    """Compare an ordered list or tuple of strings. Invalid submissions return issues.

    Validation always runs. Optional diagnostics check each stage and the links
    between them. Configuration errors and unexpected processing failures raise.
    """
    if not isinstance(config, AnalysisConfig):
        raise TypeError("Expected an AnalysisConfig.")
    if type(check) is not bool:
        raise TypeError("check must be a boolean.")

    # Snapshot a mutable submission without consuming unsupported iterables.
    submitted = tuple(texts) if isinstance(texts, list) else texts
    run = prepare_run(submitted, limits=config.limits, check=check)
    if not run.is_valid:
        return AnalysisOutcome(None, errors=run.errors, warnings=run.warnings)

    statistics = calculate_run_statistics(run, window_size=config.window_size,
                                          discovery=config.discovery, check=check)
    similarity = calculate_similarity(statistics, check=check)
    metadata = AnalysisMetadata(config, similarity.metadata)
    result = AnalysisResult(run, statistics, similarity, metadata)
    if check:
        # prepare_run has already validated both the container and every member.
        check_pipeline(result, cast(tuple[str, ...], submitted), config=config)
    return AnalysisOutcome(result, warnings=run.warnings)
