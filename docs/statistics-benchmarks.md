# Benchmarking descriptive statistics

Use the project virtual environment in a new terminal process from the repository
root. The installed spaCy English model and complete preprocessing modules are
required. Benchmark data is synthetic and timings are printed to the terminal.

```powershell
python -m benchmarks.statistics --repeat 5
python -m benchmarks.statistics --detailed --repeat 5
python -m benchmarks.statistics --memory
python -m benchmarks.statistics --case combined-limit --repeat 5
```

Use `--help` for available cases. A single invocation initialises the cached
English pipeline once and performs a short warm-up. The initialisation line
includes importing the preprocessing module. It is separate from the timed
runs. A higher repeat count can help on a busy machine. Timing defaults to five repeats. Memory defaults to one.
Use separate processes for speed and memory. Adding `--detailed` to a timing
run measures the five stages during that same run. The CLI rejects combining
`--detailed` and `--memory`.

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

The first eight scenarios reuse the preprocessing benchmark. The following two
isolate vocabulary variety at equal input size. All ten Phase 4 workloads are
retained in the same order. Phase 5 adds the following ten cases.

| Case | Purpose |
| --- | --- |
| grammar | Varied grammatical constructions and modifiers |
| phrases | Frequent predefined expressions |
| patterns | Reframing and contrast patterns |
| shared | Six distinct passages with substantial common wording |
| disjoint | Three passages with disjoint wording vocabularies |
| extended | Repeated sequences longer than the 50-word cap |
| overlap | Repeated sequences with many overlapping starts |
| dense-repetition | Repeated 200-word sentences to exercise long matches |
| maximum-ngram | All indexed lengths from 2 to 10 |
| mixed | Prose with numbers, technical references, spelling and patterns |

The N column gives the configured range. Only `maximum-ngram` changes this
setting. All cases use the same validation limits as a normal comparison.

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

## Detailed timings

| Stage | Included work |
| --- | --- |
| Basic | Phase 4 lengths, structure, vocabulary, habits, formatting, numbers, spelling and punctuation |
| Grammar | Parts of speech, word groups, composition and sentence statistics |
| Predefined | Shared word preparation plus fixed phrases and sentence patterns |
| Discovery | Per-passage wording and normalised indexes |
| Comparison | Cross-passage indexes and extended matches, including local repetitions |

Each repeat sums per-passage stage times over distinct prepared objects and
measures comparison once. Stage columns show the median of each sum. Stats
also includes orchestration and result construction. The columns need not add
to Stats. Compare ordinary timings with ordinary timings across versions.

## Python memory

`--memory` prepares a case once before tracing. Each repeat collects garbage,
starts a fresh one-frame tracemalloc session, calculates the report and collects
garbage while retaining the result. It stops tracing before optional validation.
A process already running a tracer must use another process for this command.

| Column | Meaning in MiB |
| --- | --- |
| Retained | Live traced Python allocations while holding the completed report |
| Peak | Highest concurrent traced allocation during that calculation |
| Peak extra | Peak minus retained, calculated separately for each repeat |

These are medians. Peak extra estimates temporary allocation above the retained
level. It does not measure cumulative allocation. The numbers exclude model
loading, already prepared inputs, validation, native allocations outside the
Python tracer and browser rendering. They describe the statistics step only.
Compare duplicates with distinct workloads while accounting for the different
word counts. The tracer slows execution, so memory mode omits timing columns.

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

For initial review on the development machine, compare warm total times against
50 ms for short, 500 ms for medium, 1 s for six, 3 s for individual-limit and
8 s for combined-limit. These provisional targets guide investigation. Tests
use a controlled clock and impose no machine-dependent performance limits.
