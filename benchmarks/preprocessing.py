"""Run from the repository root with python -m benchmarks.preprocessing."""

import argparse
from statistics import median
from time import perf_counter

from analysis.run import prepare_run
from analysis.validation import DEFAULT_LIMITS


def _sample(prefix: str, size: int, sentence: str) -> str:
    body = prefix + " " + (sentence + " ") * (size // len(sentence) + 1)
    return body[:size]


def scenarios() -> dict[str, list[str]]:
    prose = "We reviewed the reports and recorded the results."
    numeric = "On 2024-03-12 we sold 43 items for $1,250.50 at 10:30."
    punctuation = "“Really?!” she asked — then added (quietly), “Yes...”"
    cap = DEFAULT_LIMITS.max_characters
    combined = DEFAULT_LIMITS.max_total_characters
    medium = [_sample(name, 3000, prose) for name in ("First", "Second")]
    return {
        "short": ["A short passage.", "Another example."],
        "medium": medium,
        "six": [_sample(f"Text {n}", 1000, prose) for n in range(1, 7)],
        "individual-limit": [_sample("Long", cap, prose), "Short comparison."],
        "combined-limit": [_sample(f"Section {i}", size, prose)
                           for i, size in enumerate((cap, cap, combined - 2 * cap))],
        "duplicates": [medium[0]] * 6,
        "numbers": [_sample(name, 3000, numeric) for name in ("First", "Second")],
        "punctuation": [_sample(name, 3000, punctuation) for name in ("First", "Second")],
    }


def _time(texts: list[str]) -> float:
    start = perf_counter()
    result = prepare_run(texts)
    elapsed = perf_counter() - start
    if not result.is_valid:
        raise ValueError(f"Invalid benchmark data: {result.errors}")
    return elapsed


def main() -> None:
    samples = scenarios()
    parser = argparse.ArgumentParser(description="Time complete preprocessing runs.")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--case", choices=tuple(samples))
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    print(f"First run including model loading took {_time(samples['short']):.3f} s", flush=True)
    print(f"{'Case':<20} {'Texts':>6} {'Unique':>7} {'Characters':>12} {'Median (s)':>12}")
    for name, texts in samples.items():
        if args.case is not None and args.case != name:
            continue
        timings = [_time(texts) for _ in range(args.repeat)]
        print(f"{name:<20} {len(texts):6} {len(set(texts)):7} "
              f"{sum(map(len, texts)):12} {median(timings):12.3f}", flush=True)


if __name__ == "__main__":
    main()
