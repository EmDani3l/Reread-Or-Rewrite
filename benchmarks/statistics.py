"""Run with python -m benchmarks.statistics from the repository root."""

import argparse
import platform
from dataclasses import dataclass
from statistics import median
from time import perf_counter

from analysis.descriptive import calculate_run_statistics
from analysis.run import ProcessedRun, prepare_run
from analysis.statistics_consistency import check_run_statistics
from analysis.statistics_version import StatisticsMetadata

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


def _prepare(texts: list[str]) -> ProcessedRun:
    run = prepare_run(texts)
    if not run.is_valid:
        raise ValueError("Invalid benchmark input.")
    return run


def measure(texts: list[str], repeat: int) -> Timing:
    """Time adjacent stages in the same warmed run. Total excludes diagnostics."""
    if type(repeat) is not int or repeat < 1:
        raise ValueError("Expected a positive repeat count.")
    prep: list[float] = []
    stats: list[float] = []
    checks: list[float] = []
    totals: list[float] = []

    # Keep allocation and release of previous results outside the timed interval.
    def sample() -> tuple[int, StatisticsMetadata]:
        start = perf_counter()
        run = _prepare(texts)
        prepared = perf_counter()
        report = calculate_run_statistics(run)
        calculated = perf_counter()
        check_run_statistics(run, report)
        end = perf_counter()
        prep.append((prepared - start) * 1000)
        stats.append((calculated - prepared) * 1000)
        checks.append((end - calculated) * 1000)
        totals.append((calculated - start) * 1000)
        return run.total_word_count, report.metadata

    words, metadata = sample()
    for _ in range(1, repeat):
        words, metadata = sample()
    return Timing(len(texts), len(set(texts)), sum(map(len, texts)), words,
                  median(prep), median(stats), median(checks), median(totals), metadata)


def _load_model() -> None:
    from analysis.preprocessing import get_nlp
    get_nlp()


def main(argv: list[str] | None = None) -> None:
    samples = scenarios()
    parser = argparse.ArgumentParser(description="Benchmark preprocessing and descriptive statistics.")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--case", choices=tuple(samples))
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    started = perf_counter()
    _load_model()
    print(f"Model initialisation {(perf_counter() - started) * 1000:.2f} ms", flush=True)
    warm = calculate_run_statistics(_prepare(samples["short"]), check=True)
    metadata = warm.metadata
    print(f"Statistics {metadata.statistics_version} | MATTR window {metadata.window_size}")
    versions = metadata.preprocessing
    if versions is not None:
        print(f"Preprocessing {versions.preprocessing} | spaCy {versions.spacy} | {versions.model}")
    print(f"Medians in ms over {args.repeat} run(s). Total excludes optional checking.")
    print(f"{'Case':<18} {'Texts':>5} {'Unique':>6} {'Chars':>7} {'Words':>7} "
          f"{'Prepare':>10} {'Stats':>10} {'Check':>10} {'Total':>10}")
    for name, texts in samples.items():
        if args.case is None or name == args.case:
            t = measure(texts, args.repeat)
            print(f"{name:<18} {t.passages:5} {t.unique:6} {t.characters:7} {t.words:7} "
                  f"{t.preprocessing_ms:10.3f} {t.statistics_ms:10.3f} "
                  f"{t.checking_ms:10.3f} {t.total_ms:10.3f}", flush=True)


if __name__ == "__main__":
    main()
