# Benchmarking descriptive statistics

Use the project virtual environment in a new terminal process from the repository
root. The installed spaCy English model and complete preprocessing modules are
required. Benchmark data is synthetic and timings are printed to the terminal.

```powershell
python -m benchmarks.statistics --repeat 5
python -m benchmarks.statistics --case combined-limit --repeat 5
```

Use `--help` for available cases. A single invocation initialises the cached
English pipeline once and performs a short warm-up. The initialisation line
includes importing the preprocessing module. It is separate from the timed
runs. A higher repeat count can help on a busy machine. The default is five.

## Workloads

| Case | Purpose |
| --- | --- |
| short | Two brief passages and fixed per-run costs |
| medium | Two 3,000-character passages |
| six | Six distinct 1,000-character passages |
| individual-limit | One maximum-length passage plus a short comparison |
| combined-limit | Three passages filling the combined character limit |
| duplicates | Six copies of one passage to exercise caching |
| numbers | Dates, currency, numbers and ambiguous separators |
| punctuation | Quotes, parentheses, dashes and punctuation sequences |
| repetition | Two passages of repeated synthetic words |
| vocabulary | Same character lengths and word counts with distinct synthetic words |

The first eight scenarios reuse the preprocessing benchmark. The two additional
cases isolate vocabulary variety at equal input size. Generated words are
alphabetic to avoid accidentally testing technical identifier recognition.

## Reading the output

Each row shows submitted and unique text counts, characters and written words
across all submitted positions, including duplicates. All timing columns report
medians in milliseconds.

| Column | Measurement |
| --- | --- |
| Prepare | Validate and preprocess the submitted run with the warm model |
| Stats | Calculate the statistics of the resulting prepared run |
| Check | Validate those results separately with `check_run_statistics` |
| Total | Elapsed time from the start of Prepare to the end of Stats |

Total is the median of actual per-repeat totals. Separate medians need not add
up to it. Optional preprocessing diagnostics, model startup, database operations
and browser rendering are outside this total. A failed check stops the benchmark.
The automated tests use a controlled clock and check the arithmetic independently
of computer speed.

## Keeping a baseline

Record the date, commit, operating system, processor, Python and dependency
versions, statistics version, MATTR window size and repeat count with the output.
The command prints the software versions and settings. To capture the output
locally in PowerShell, use a different filename for each comparison.

```powershell
git rev-parse --short HEAD
python -m benchmarks.statistics --repeat 5 | Tee-Object -FilePath "$HOME\statistics-baseline.txt"
```

Repeat comparisons on the same machine under similar load and power settings.
Review the individual and combined limits before changing validation caps.
Investigate persistent shifts by stage. A large Check time affects diagnostic
runs only. No fixed timing threshold is used in the test suite.
