"""Public storage API. Supply original passages separately in submission order."""

from hashlib import sha256
from typing import Any

from .analysis_config import AnalysisConfig
from .analysis_results import AnalysisResult
from .similarity_version import SimilarityMetadata
from .statistics_version import StatisticsMetadata
from .storage_json import array, check_tree, decode, encode, integer, label, record, require
from .storage_passages import pack_passage, read_passage
from .storage_phrases import pack_discovery, read_discovery
from .storage_records import Reader, Writer
from .storage_scores import pack_scores, read_scores
from .stored_results import (
    SCHEMA_VERSION, DeserialisationError, SerialisationError, SourceMismatchError,
    StoredAnalysisResult, StoredMetadata, StoredStatistics, UnsupportedSchemaError,
)
from .validation import Issue
from .version import PreprocessingVersions

__all__ = [
    "SCHEMA_VERSION", "StoredAnalysisResult", "SerialisationError", "DeserialisationError",
    "SourceMismatchError", "UnsupportedSchemaError", "serialise_result", "deserialise_result",
    "dumps_result", "loads_result",
]

Result = AnalysisResult | StoredAnalysisResult
_ROOT = ("schema_version analysis_version metadata configuration summary passages statistics "
         "phrase_discovery similarity warnings")
_VERSIONS = ("preprocessing_version statistics_version similarity_version spacy_version "
             "model_version linguistic_version punctuation_version phrase_version pattern_version")
_SUMMARY = ("passage_count", "unique_passage_count", "pair_count", "total_word_count",
            "total_character_count")
_INVALID = (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError, RecursionError)


def _metadata(result: Result) -> dict:
    meta = result.metadata
    p, s = meta.preprocessing, meta.statistics
    return {"preprocessing_version": p.preprocessing, "statistics_version": s.statistics_version,
            "similarity_version": meta.similarity_version, "spacy_version": p.spacy,
            "model_version": p.model, "linguistic_version": p.linguistic,
            "punctuation_version": p.punctuation, "phrase_version": s.phrase_version,
            "pattern_version": s.pattern_version, "min_extended": s.min_extended,
            "max_extended": s.max_extended}


def _read_metadata(data: dict) -> StoredMetadata:
    config: AnalysisConfig = Reader().unpack(AnalysisConfig, data["configuration"])
    meta = record(data["metadata"], _VERSIONS + " min_extended max_extended")
    for name in _VERSIONS.split():
        label(meta[name])
    lo = integer(meta["min_extended"], 1)
    hi = integer(meta["max_extended"], lo)
    prep = PreprocessingVersions(meta["spacy_version"], meta["model_version"],
                                 meta["linguistic_version"], meta["punctuation_version"],
                                 meta["preprocessing_version"])
    stats = StatisticsMetadata(config.window_size, prep, meta["statistics_version"], config.discovery,
                               meta["phrase_version"], meta["pattern_version"], lo, hi)
    return StoredMetadata(config, SimilarityMetadata(stats, meta["similarity_version"]),
                          label(data["analysis_version"]))


def _reference(position: int, text: str, ref: int) -> dict:
    return {"position": position, "statistics_ref": ref, "character_count": len(text),
            "sha256": sha256(text.encode("utf-8")).hexdigest()}


def serialise_result(result: Result) -> dict[str, Any]:
    """Return detached JSON primitives suitable for a JSONField. No full source field."""
    if not isinstance(result, (AnalysisResult, StoredAnalysisResult)):
        raise SerialisationError("Supply a completed comparison result.")
    try:
        if isinstance(result, AnalysisResult):
            passages = result.preprocessing.passages
            warnings = result.preprocessing.warnings
        else:
            passages = result.passages
            warnings = result.warnings
        seen: dict[str, int] = {}
        references, measurements = [], []
        for i, (p, stats) in enumerate(zip(passages, result.statistics.passages, strict=True)):
            text = p.original_text
            require(text == stats.discovery.source.text)
            if text not in seen:
                seen[text] = len(measurements)
                measurements.append(pack_passage(p, stats))
            references.append(_reference(i, text, seen[text]))
        pack = Writer().pack
        data = {"schema_version": SCHEMA_VERSION, "analysis_version": result.analysis_version,
                "metadata": _metadata(result), "configuration": pack(result.metadata.config),
                "summary": {k: getattr(result, k) for k in _SUMMARY},
                "passages": references, "statistics": measurements,
                "phrase_discovery": pack_discovery(result.statistics.discovery),
                "similarity": pack_scores(result.similarity), "warnings": pack(warnings)}
        check_tree(data)
        return data
    except _INVALID:
        raise SerialisationError("Could not serialise this comparison.") from None


def _sources(data: dict, texts: object, config: AnalysisConfig):
    limits = config.limits
    rows = array(data["passages"])
    require(2 <= len(rows) <= limits.max_passages)
    if not isinstance(texts, (tuple, list)) or len(texts) != len(rows):
        raise SourceMismatchError("Supply every original passage in order.")
    unique: dict[str, int] = {}
    refs = []
    total = 0
    for i, (raw, text) in enumerate(zip(rows, texts, strict=True)):
        row = record(raw, "position statistics_ref character_count sha256")
        require(integer(row["position"]) == i)
        size = integer(row["character_count"], 1, limits.max_characters)
        total += size
        require(total <= limits.max_total_characters)
        if type(text) is not str or len(text) != size:
            raise SourceMismatchError("Original passage length or type differs.")
        ref = unique.setdefault(text, len(unique))
        if _reference(i, text, ref)["sha256"] != row["sha256"]:
            raise SourceMismatchError("Original passage contents or order differ.")
        require(integer(row["statistics_ref"]) == ref)
        refs.append(ref)
    return tuple(unique), refs


def _read_v1(data: dict, texts: object) -> StoredAnalysisResult:
    record(data, _ROOT)
    meta = _read_metadata(data)
    unique, refs = _sources(data, texts, meta.config)
    rows = array(data["statistics"], len(unique))
    decoded = [read_passage(row, text, meta.statistics)
               for row, text in zip(rows, unique, strict=True)]
    passages = tuple(decoded[i][0] for i in refs)
    tables = tuple(decoded[i][1] for i in refs)
    def catalogue(table, kind):
        return tuple((e.key, e.category, e.label) for e in getattr(table.phrases, kind).entries)

    for kind in ("fixed", "patterns"):
        expected = catalogue(tables[0], kind)
        require(all(catalogue(t, kind) == expected for t in tables[1:]))
    discovery = read_discovery(data["phrase_discovery"], tuple(t.discovery for t in tables), meta.statistics)
    stats = StoredStatistics(tables, discovery, meta.statistics)
    similarity = read_scores(data["similarity"], stats, meta.similarity)
    warnings = Reader().unpack(tuple[Issue, ...], data["warnings"])
    for issue in warnings:
        label(issue.code)
        label(issue.message)
        if issue.passage_number is not None:
            integer(issue.passage_number, 1, len(refs))
    result = StoredAnalysisResult(passages, stats, similarity, meta, warnings)
    summary = record(data["summary"], " ".join(_SUMMARY))
    require(all(integer(summary[k]) == getattr(result, k) for k in _SUMMARY))
    return result


def deserialise_result(data: object, texts: object) -> StoredAnalysisResult:
    """Rebind stored measurements to exact originals without running the language pipeline."""
    try:
        check_tree(data)
        if not isinstance(data, dict):
            raise DeserialisationError("Expected a saved comparison object.")
        if integer(data["schema_version"]) != SCHEMA_VERSION:
            raise UnsupportedSchemaError("Unsupported saved comparison schema.")
        return _read_v1(data, texts)
    except DeserialisationError:
        raise
    except _INVALID:
        raise DeserialisationError("Malformed saved comparison.") from None


def dumps_result(result: Result) -> str:
    """Produce deterministic, compact Unicode JSON."""
    try:
        return encode(serialise_result(result))
    except SerialisationError:
        raise
    except _INVALID:
        raise SerialisationError("Could not encode this comparison.") from None


def loads_result(text: str, texts: object) -> StoredAnalysisResult:
    """Read strict JSON and reconstruct a stored comparison."""
    try:
        data = decode(text)
    except _INVALID:
        raise DeserialisationError("Invalid comparison JSON.") from None
    return deserialise_result(data, texts)
