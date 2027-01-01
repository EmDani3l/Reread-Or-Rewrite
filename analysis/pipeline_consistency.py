"""Check links between already checked stages without rescoring or expanding evidence."""

from itertools import combinations

from .analysis_config import AnalysisConfig
from .analysis_results import AnalysisResult
from .analysis_version import ANALYSIS_VERSION
from .version import PreprocessingVersions


class PipelineConsistencyError(ValueError):
    """The assembled result disagrees with the submission or its stage results."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PipelineConsistencyError(message)


def _check(result: AnalysisResult, texts: tuple[str, ...] | list[str], config: AnalysisConfig) -> None:
    run, stats, report = result.preprocessing, result.statistics, result.similarity
    n = len(texts)
    _require(result.metadata.config == config and result.analysis_version == ANALYSIS_VERSION,
             "Incorrect analysis settings or version.")
    _require(2 <= n <= config.limits.max_passages and run.is_valid
             and n == run.passage_count == stats.passage_count == report.passage_count
             == len(stats.discovery.passages), "Incorrect passage count.")
    _require(run.versions is stats.metadata.preprocessing and stats.metadata is report.metadata.statistics
             and report.metadata is result.metadata.similarity and stats.metadata.window_size == config.window_size
             and stats.discovery.config == stats.metadata.discovery == config.discovery,
             "Inconsistent stage metadata.")
    _require(all(w.passage_number is None or 1 <= w.passage_number <= n for w in run.warnings),
             "Invalid warning position.")

    first_seen: dict[str, int] = {}
    for i, text in enumerate(texts):
        p, s, inputs = run.passages[i], stats.passages[i], report.inputs[i]
        _require(text == p.original_text == s.discovery.source.text
                 and s.lengths.character_count == len(text) and s.lengths.word_count == p.word_count,
                 "Passage order, original text or lengths changed.")
        _require(s.metadata == stats.metadata and PreprocessingVersions.from_passage(p) == run.versions
                 and s.discovery.config == config.discovery, "Incorrect passage metadata.")
        _require(s.discovery is stats.discovery.passages[i]
                 and s.discovery.source is inputs.wording.source is inputs.content.source,
                 "Incorrect discovery or vocabulary source.")
        first = first_seen.setdefault(text, i)
        _require(p is run.passages[first] and s is stats.passages[first] and inputs is report.inputs[first],
                 "Duplicate passage calculations were not reused.")

    _require(len(first_seen) == result.unique_passage_count, "Incorrect distinct passage count.")
    _require(report.pair_count == n * (n - 1) // 2, "Incorrect pair count.")
    for pair, (i, j) in zip(report.pairs, combinations(range(n), 2), strict=True):
        _require((pair.positions.first, pair.positions.second) == (i, j)
                 and pair.phrases.config == config.discovery, "Incorrect pair order or settings.")
        a, b = report.inputs[i], report.inputs[j]
        _require(pair.wording.first is a.wording and pair.wording.second is b.wording
                 and pair.content.first is a.content and pair.content.second is b.content,
                 "Incorrect pair references.")


def check_pipeline(result: AnalysisResult, texts: tuple[str, ...] | list[str], *,
                   config: AnalysisConfig) -> None:
    """Check assembly against the original ordered texts and the caller's settings."""
    try:
        _check(result, texts, config)
    except PipelineConsistencyError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise PipelineConsistencyError("Malformed pipeline result.") from exc
