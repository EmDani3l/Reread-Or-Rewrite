"""Run with python -m benchmarks.statistics from the repository root."""

import argparse
import gc
import platform
import tracemalloc
from contextlib import nullcontext
from dataclasses import dataclass
from statistics import median
from time import perf_counter

from analysis.descriptive import calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.run import ProcessedRun, prepare_run
from analysis.statistics_consistency import check_run_statistics
from analysis.statistics_timing import STAGES, collect_timings
from analysis.statistics_version import StatisticsMetadata

from .linguistic import scenarios as linguistic_scenarios, settings
from .preprocessing import scenarios as preprocessing_scenarios


def _word(i: int) -> str:
    """Four letters for each synthetic term, avoiding numbers and identifiers."""
    return "word" + "".join(chr(97 + (i // 26**n) % 26) for n in range(3, -1, -1))


def scenarios() -> dict[str, list[str]]:
    cases = preprocessing_scenarios()
    for name, distinct in (("repetition", False), ("vocabulary", True)):
        texts = []
        for prefix in ("First", "Other"):
            sentences = [" ".join(_word(i if distinct else 0) for i in range(j, j + 10)) + "."
                         for j in range(0, 500, 10)]
            texts.append(prefix + ". " + " ".join(sentences))
        cases[name] = texts
    cases.update(linguistic_scenarios())
    return cases


@dataclass(frozen=True)
class Timing:
    passages: int
    unique: int
    characters: int
    words: int
    preprocessing_ms: float
    statistics_ms: float
    checking_ms: float
    total_ms: float
    metadata: StatisticsMetadata
    stages_ms: tuple[float, ...] = ()


@dataclass(frozen=True)
class Memory:
    passages: int
    unique: int
    words: int
    retained_bytes: float
    peak_bytes: float
    headroom_bytes: float


def _prepare(texts: list[str]) -> ProcessedRun:
    run = prepare_run(texts)
    if not run.is_valid:
        raise ValueError("Invalid benchmark input.")
    return run


def measure(texts: list[str], repeat: int, *, discovery: DiscoveryConfig = DiscoveryConfig(),
            detailed: bool = False) -> Timing:
    """Time adjacent stages in the same warmed run. Total excludes diagnostics."""
    if type(repeat) is not int or repeat < 1:
        raise ValueError("Expected a positive repeat count.")
    prep: list[float] = []
    stats: list[float] = []
    checks: list[float] = []
    totals: list[float] = []
    stages: list[tuple[float, ...]] = []

    # Keep allocation and release of previous results outside the timed interval.
    def sample() -> tuple[int, StatisticsMetadata]:
        start = perf_counter()
        run = _prepare(texts)
        prepared = perf_counter()
        with collect_timings() if detailed else nullcontext() as elapsed:
            report = calculate_run_statistics(run, discovery=discovery)
        calculated = perf_counter()
        check_run_statistics(run, report)
        end = perf_counter()
        if elapsed is not None:
            stages.append(tuple(elapsed[k] * 1000 for k in STAGES))
        prep.append((prepared - start) * 1000)
        stats.append((calculated - prepared) * 1000)
        checks.append((end - calculated) * 1000)
        totals.append((calculated - start) * 1000)
        return run.total_word_count, report.metadata

    words, metadata = sample()
    for _ in range(1, repeat):
        words, metadata = sample()
    return Timing(len(texts), len(set(texts)), sum(map(len, texts)), words,
                  median(prep), median(stats), median(checks), median(totals), metadata,
                  tuple(median(column) for column in zip(*stages)))


def measure_memory(texts: list[str], repeat: int = 1, *,
                   discovery: DiscoveryConfig = DiscoveryConfig()) -> Memory:
    """Measure additional Python allocations with prepared inputs already resident."""
    if type(repeat) is not int or repeat < 1:
        raise ValueError("Expected a positive repeat count.")
    if tracemalloc.is_tracing():
        raise RuntimeError("Memory profiling needs a fresh tracing session.")
    run = _prepare(texts)

    def sample() -> tuple[int, int, int]:
        gc.collect()
        tracemalloc.start(1)
        try:
            report = calculate_run_statistics(run, discovery=discovery)
            gc.collect()
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        check_run_statistics(run, report)
        return current, peak, peak - current

    samples = [sample() for _ in range(repeat)]
    retained, peak, headroom = (median(column) for column in zip(*samples))
    return Memory(len(texts), len(set(texts)), run.total_word_count, retained, peak, headroom)


def _load_model() -> None:
    from analysis.preprocessing import get_nlp
    get_nlp()


def main(argv: list[str] | None = None) -> None:
    samples = scenarios()
    parser = argparse.ArgumentParser(description="Benchmark preprocessing and descriptive statistics.")
    parser.add_argument("--repeat", type=int, help="Default 5 for timing, 1 for memory.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--detailed", action="store_true", help="Show per-stage timings.")
    mode.add_argument("--memory", action="store_true", help="Trace statistics allocations separately.")
    parser.add_argument("--case", choices=tuple(samples))
    args = parser.parse_args(argv)
    if args.repeat is None:
        args.repeat = 1 if args.memory else 5
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    started = perf_counter()
    _load_model()
    if not args.memory:
        print(f"Model initialisation {(perf_counter() - started) * 1000:.2f} ms", flush=True)
    warm = calculate_run_statistics(_prepare(samples["short"]), check=True)
    metadata = warm.metadata
    print(f"Statistics {metadata.statistics_version} | MATTR window {metadata.window_size}")
    versions = metadata.preprocessing
    if versions is not None:
        print(f"Preprocessing {versions.preprocessing} | spaCy {versions.spacy} | {versions.model}")
    print(f"Phrase catalogue {metadata.phrase_version} | Patterns {metadata.pattern_version} | "
          f"Extended {metadata.min_extended}-{metadata.max_extended} words")
    if args.memory:
        print(f"Median MiB over {args.repeat} run(s). Python statistics allocations only.")
        print(f"{'Case':<18} {'N':>4} {'Texts':>5} {'Unique':>6} {'Words':>7} "
              f"{'Retained':>10} {'Peak':>10} {'Peak extra':>11}")
    else:
        print(f"Medians in ms over {args.repeat} run(s). Total excludes optional checking.")
        columns = "".join(f" {k:>10}" for k in STAGES) if args.detailed else ""
        print(f"{'Case':<18} {'N':>4} {'Texts':>5} {'Unique':>6} {'Chars':>7} {'Words':>7} "
              f"{'Prepare':>10} {'Stats':>10} {'Check':>10} {'Total':>10}{columns}")
    for name, texts in samples.items():
        if args.case is not None and name != args.case:
            continue
        config = settings(name)
        lengths = f"{config.min_n}-{config.max_n}"
        label = f"{name:<18} {lengths:>4}"
        if args.memory:
            m = measure_memory(texts, args.repeat, discovery=config)
            mib = 1024 ** 2
            print(f"{label} {m.passages:5} {m.unique:6} {m.words:7} "
                  f"{m.retained_bytes / mib:10.3f} {m.peak_bytes / mib:10.3f} "
                  f"{m.headroom_bytes / mib:11.3f}", flush=True)
        else:
            t = measure(texts, args.repeat, discovery=config, detailed=args.detailed)
            detail = "".join(f" {value:10.3f}" for value in t.stages_ms)
            print(f"{label} {t.passages:5} {t.unique:6} {t.characters:7} {t.words:7} "
                  f"{t.preprocessing_ms:10.3f} {t.statistics_ms:10.3f} "
                  f"{t.checking_ms:10.3f} {t.total_ms:10.3f}{detail}", flush=True)


if __name__ == "__main__":
    main()
