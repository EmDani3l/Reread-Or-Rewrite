# Benchmarking similarity

Run each command separately from the repository root in the project virtual
environment. Install the English model and preprocessing dependencies first.
The benchmark uses synthetic inputs and prints measurements to the terminal.

```powershell
python -m benchmarks.similarity --repeat 5
python -m benchmarks.similarity --detailed --repeat 5
python -m benchmarks.similarity --memory
python -m benchmarks.similarity --case six-maximum-ngram --repeat 5
```

Timing defaults to five repeats. Memory defaults to one. Use `--help` for the
case names. Repeats must be positive. Memory and detailed timing are separate
modes. Each invocation loads the model once and performs a short warm-up.
Model startup, databases, persistence and page rendering are outside the warm
total. An invalid input or failed consistency check stops the benchmark.

## Workloads

The first twenty cases keep the texts, order and settings of the
[statistics benchmark](statistics-benchmarks.md). Ten more cases exercise
specific relationships.

| Case | Input and purpose |
| --- | --- |
| identical | Two identical submissions exercise reuse and identity scores |
| reordered | The same wording frequencies with a different word order |
| proportional | One passage repeated twice, including sentence boundaries |
| partial-overlap | Half of the synthetic vocabulary shared between two inputs |
| frequency-skew | The same two expressions repeated in opposite proportions |
| empty-content | Grammatical words to exercise stop-word exclusions |
| empty-phrases | Single words separated by punctuation, with no eligible bigrams |
| six-shared | Six passages sharing a prefix with distinct endings |
| six-disjoint | Six disjoint synthetic wording vocabularies |
| six-maximum-ngram | Six distinct texts, 143,874 characters, 15 pairs and lengths 2–10 |

Both maximum-ngram cases select lengths 2–10. Other cases use 2–5. The largest
six-passage case exercises 270 combinations of pair, view and length. All
inputs use the existing validation limits.

## Standard times

Rows show the length range N, submitted and unique text counts, pair count,
characters and written words. Submitted totals include duplicate positions.
All times are medians in milliseconds.

| Column | Work included |
| --- | --- |
| Prepare | Validate and preprocess with a warm language model |
| Stats | Calculate passage statistics and cross-passage discovery |
| Similarity | Build the similarity report, including all configured scores |
| Check | Run the ordinary [similarity checker](similarity-consistency.md) separately |
| Total | Elapsed time from the start of Prepare to the end of Similarity |

Each repeat measures its own total. The median of these totals can differ
from the sum of the separate medians. The Check column excludes upstream
diagnostics and the optional deep evidence audit. For Phase 5 comparisons
use the earlier benchmark's Prepare and Stats columns. Its Check column
measures a different operation.

## Detailed times

The first four extra columns measure the real scoring pass. The remaining
columns measure one read operation each after the report is complete. They
are outside Total. Individual short reads can be noisy.

| Column | Work included |
| --- | --- |
| VocabIndex | Vocabulary lookups and magnitudes on cache misses |
| VocabScore | Both vocabulary comparisons across all unique position pairs |
| PhraseVec | Occurrence totals and magnitudes for uncached phrase indexes |
| PhraseScore | Pairwise phrase scoring and cache access excluding PhraseVec |
| Pair | Reverse lookup of positions 1 and 0, including evidence orientation |
| Matrix | One wording cosine phrase matrix at the shortest configured length |
| WordPage | First 25 wording terms in the first pair, sorted by absolute rate difference |
| PhrasePage | Equivalent phrase query at the shortest configured length |

Page queries use rates per 25 written words. They include ranking and creating
the selected rows. They exclude expanding all highlights and rendering HTML.
Stage times can differ from Similarity because of orchestration, timer overhead
and medians. Compare ordinary runs across commits and use detailed runs for
investigation.

## Python allocations

Memory mode prepares the passages and statistics once before tracing. Each
repeat runs garbage collection and opens a fresh one-frame `tracemalloc`
session to measure similarity. Retained is the live allocation while holding
the report. Peak is the largest concurrent allocation. PeakExtra is peak
minus retained for that repeat. Each column shows the median in MiB.

Matrix, WordPage and PhrasePage show additional peaks measured in separate
sessions with the completed report already resident. These peaks cannot be
added to infer process memory. Measurements exclude existing inputs, the
language model, diagnostics and native allocations outside Python tracing.
Use a fresh process if a tracer is already active.

## Reviewing a baseline

Record the Git commit, machine, processor, power settings and printed software
versions. Run the same case under similar load if a result changes sharply.
These provisional thresholds guide investigation on the development machine.

| Case | Similarity | Warm total |
| --- | ---: | ---: |
| short | 10 ms | 50 ms |
| medium | 50 ms | 500 ms |
| six | 100 ms | 1 s |
| individual-limit | 300 ms | 3 s |
| combined-limit | 750 ms | 8 s |

Initial read targets are 5 ms for a pair, 10 ms for one matrix, 50 ms for
a typical evidence page and 250 ms for a page from a large input. Check for
repeatable changes before optimising or revising input limits. The test
suite has no elapsed-time thresholds.
