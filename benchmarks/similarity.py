"""Warm end-to-end timings and isolated similarity allocation measurements."""

import argparse
import gc
import platform
import tracemalloc
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from statistics import median
from time import perf_counter
from typing import TypeVar

from analysis.descriptive import calculate_run_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.ngrams import DiscoveryConfig
from analysis.run import ProcessedRun, prepare_run
from analysis.similarity import SimilarityReport, calculate_similarity
from analysis.similarity_consistency import check_similarity
from analysis.similarity_timing import STAGES, collect_timings
from analysis.similarity_version import SIMILARITY_VERSION

from .similarity_cases import scenarios, settings

TIMES = ("Prepare", "Stats", "Similarity", "Check", "Total")
QUERIES = ("Pair", "Matrix", "WordPage", "PhrasePage")
MEMORY = ("Retained", "Peak", "PeakExtra", "Matrix", "WordPage", "PhrasePage")
_T = TypeVar("_T")


@dataclass(frozen=True)
class Measurement:
    words: int
    pairs: int
    values: dict[str, float]


def _prepare(texts: list[str]) -> ProcessedRun:
    run = prepare_run(texts)
    if not run.is_valid:
        raise ValueError("Invalid benchmark input.")
    return run


def _queries(report: SimilarityReport) -> dict[str, Callable[[], object]]:
    # Time the individual operations on the same pair, without charging lookup to each page.
    pair = report.pair(0, 1)
    n = report.metadata.statistics.discovery.min_n
    phrases = pair.phrases.at(n)
    query = FrequencyQuery(unit=25, sort="absolute", limit=25)
    return {
        "Pair": lambda: report.pair(1, 0),
        "Matrix": lambda: report.phrase_matrix(n, "wording", "cosine"),
        "WordPage": lambda: pair.wording.frequencies(query),
        "PhrasePage": lambda: phrases.frequencies(query),
    }


def _time_call(call: Callable[[], object]) -> float:
    start = perf_counter()
    result = call()
    elapsed = perf_counter() - start
    del result
    return elapsed


def _repeat(repeat: int) -> None:
    if type(repeat) is not int or repeat < 1:
        raise ValueError("Expected a positive repeat count.")


def _medians(samples: list[Measurement]) -> Measurement:
    first = samples[0]
    return Measurement(first.words, first.pairs, {
        key: median(sample.values[key] for sample in samples) for key in first.values
    })


def measure(texts: list[str], repeat: int = 5, *, discovery: DiscoveryConfig = DiscoveryConfig(),
            detailed: bool = False) -> Measurement:
    """Medians in milliseconds. Queries, model startup and checks fall outside Total."""
    _repeat(repeat)

    def sample() -> Measurement:
        start = perf_counter()
        run = _prepare(texts)
        ready = perf_counter()
        stats = calculate_run_statistics(run, discovery=discovery)
        counted = perf_counter()
        with collect_timings() if detailed else nullcontext() as stages:
            report = calculate_similarity(stats)
        scored = perf_counter()
        check_similarity(stats, report)
        checked = perf_counter()
        seconds = dict(zip(TIMES, (ready - start, counted - ready, scored - counted,
                                   checked - scored, scored - start), strict=True))
        if stages is not None:
            seconds.update(stages)
            seconds.update({key: _time_call(call) for key, call in _queries(report).items()})
        return Measurement(run.total_word_count, report.pair_count,
                           {key: value * 1000 for key, value in seconds.items()})

    return _medians([sample() for _ in range(repeat)])


def _trace(call: Callable[[], _T]) -> tuple[_T, int, int]:
    """Measure one operation against already resident inputs. Stop even on failure."""
    gc.collect()
    tracemalloc.start(1)
    try:
        result = call()
        gc.collect()
        current, peak = tracemalloc.get_traced_memory()
        return result, current, peak
    finally:
        tracemalloc.stop()


def measure_memory(texts: list[str], repeat: int = 1, *,
                   discovery: DiscoveryConfig = DiscoveryConfig()) -> Measurement:
    """Additional traced bytes, with a separate trace per query and per report."""
    _repeat(repeat)
    if tracemalloc.is_tracing():
        raise RuntimeError("Use a fresh process without an active allocation tracer.")
    run = _prepare(texts)
    stats = calculate_run_statistics(run, discovery=discovery)

    def sample() -> Measurement:
        report, live, peak = _trace(lambda: calculate_similarity(stats))
        check_similarity(stats, report)
        calls = _queries(report)
        values: dict[str, float] = {"Retained": live, "Peak": peak, "PeakExtra": peak - live}
        for name in MEMORY[3:]:
            values[name] = _trace(calls[name])[2]
        return Measurement(run.total_word_count, report.pair_count, values)

    return _medians([sample() for _ in range(repeat)])


def _load_model() -> None:
    from analysis.preprocessing import get_nlp
    get_nlp()


def main(argv: list[str] | None = None) -> None:
    cases = scenarios()
    parser = argparse.ArgumentParser(description="Benchmark the analysis pipeline through similarity.")
    parser.add_argument("--case", choices=tuple(cases))
    parser.add_argument("--repeat", type=int, help="Default 5 for timing, 1 for memory.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--detailed", action="store_true", help="Show scoring stages and read operations.")
    mode.add_argument("--memory", action="store_true", help="Isolate similarity and query allocations.")
    args = parser.parse_args(argv)
    if args.repeat is None:
        args.repeat = 1 if args.memory else 5
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.memory and tracemalloc.is_tracing():
        parser.error("Memory mode requires a fresh tracing session.")

    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    start = perf_counter()
    _load_model()
    if not args.memory:
        print(f"Model initialisation {(perf_counter() - start) * 1000:.2f} ms", flush=True)
    warm = calculate_run_statistics(_prepare(cases["short"]), check=True)
    calculate_similarity(warm, check=True)
    meta = warm.metadata
    print(f"Similarity {SIMILARITY_VERSION} | Statistics {meta.statistics_version} | MATTR window {meta.window_size}")
    versions = meta.preprocessing
    if versions is not None:
        print(f"Preprocessing {versions.preprocessing} | spaCy {versions.spacy} | {versions.model}")
    print(f"Phrase catalogue {meta.phrase_version} | Patterns {meta.pattern_version} | "
          f"Extended {meta.min_extended}-{meta.max_extended} words")
    if args.memory:
        columns = MEMORY
        print(f"Median MiB over {args.repeat} run(s). Additional Python allocations. Queries show separate peaks.")
    else:
        columns = TIMES + (STAGES + QUERIES if args.detailed else ())
        print(f"Medians in ms over {args.repeat} run(s). Total excludes checks and queries.")
    print(f"{'Case':<18} {'N':>4} {'Texts':>5} {'Unique':>6} {'Pairs':>5} {'Chars':>7} {'Words':>7}"
          + "".join(f" {key:>11}" for key in columns))
    for name, texts in cases.items():
        if args.case is not None and name != args.case:
            continue
        config = settings(name)
        if args.memory:
            sample = measure_memory(texts, args.repeat, discovery=config)
        else:
            sample = measure(texts, args.repeat, discovery=config, detailed=args.detailed)
        divisor = 1024 ** 2 if args.memory else 1
        lengths = f"{config.min_n}-{config.max_n}"
        print(f"{name:<18} {lengths:>4} {len(texts):5} {len(set(texts)):6} {sample.pairs:5} "
              f"{sum(map(len, texts)):7} {sample.words:7}"
              + "".join(f" {sample.values[k] / divisor:11.3f}" for k in columns), flush=True)


if __name__ == "__main__":
    main()
