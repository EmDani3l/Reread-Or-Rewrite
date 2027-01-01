# Checking a similarity report

The similarity layer consumes a completed statistics report. It uses stored
vocabulary entries, word positions, n-gram indexes and pair counts. Both
diagnostic modes operate on those in-memory objects and need no language model.

## Choosing a check

| Operation | Work |
| --- | --- |
| `calculate_similarity(stats)` | Check compatibility, index terms and score each submitted pair |
| `calculate_similarity(stats, check=True)` | Also check the report, relationships and every supported matrix |
| `check_similarity(stats, report)` | Apply the same checks to a report you already hold |
| `check_similarity(stats, report, evidence=True)` | Also inspect every term and phrase in each pair and its source evidence |

```python
from analysis.descriptive import calculate_run_statistics
from analysis.run import prepare_run
from analysis.similarity import calculate_similarity
from analysis.similarity_consistency import check_similarity

run = prepare_run(["Cats chase mice.", "Cats chase birds."], check=True)
if run.is_valid:
    stats = calculate_run_statistics(run, check=True)
    report = calculate_similarity(stats)
    check_similarity(stats, report, evidence=True)
```

Supply the same statistics objects that produced the report. A failed
similarity check raises `SimilarityConsistencyError`. Keep validation errors
and short-input warnings from preprocessing separate. Use the
[statistics checks](statistics-consistency.md) to verify upstream annotations
and extraction rules against the prepared passages.

## Scores and relationships

Each wording or content vocabulary comparison and each configured phrase
length and view uses its own pair of frequency vectors. The checker independently
recounts shared keys, products and magnitudes from the supplied statistics.

- The union equals shared plus both exclusive counts. Adding another passage
  leaves a pair's union unchanged.
- With two nonempty inputs, Jaccard cannot exceed either directional coverage.
  Full coverage means every distinct source key appears in the target.
- A shared key has positive counts on both sides. Zero shared keys therefore
  imply a zero dot product. For eligible inputs Jaccard, coverage and cosine
  must agree about whether any overlap exists.
- The squared dot product cannot exceed the product of squared magnitudes.
  Exact equality for nonempty inputs means proportional counts. Cosine and
  Jaccard must then both be one. Identical key sets can still have different
  proportions. Neither Jaccard nor cosine has to be larger in general.
- Exact counts and positions use integer comparisons. Scores use unrounded
  fractions with relative tolerance of 1e-12 where floating-point arithmetic
  is involved. The evidence audit also allows absolute error of 1e-14 near zero.
- Empty inputs use the view-specific first, second or both missing reason.
  An available zero and an unavailable score have different meanings.

## Pair and matrix checks

For two to six passages the report contains 1, 3, 6, 10 or 15 unordered
pairs, stored in submission order. A reverse lookup swaps directional coverage,
first and second evidence, missing reasons and the sign of frequency changes.
Jaccard and cosine stay symmetric. Matrix rows are sources. Each diagonal
is one for eligible inputs and unavailable otherwise.

The checker verifies the six vocabulary matrices and three phrase metrics
for both views at each selected length. This gives 30 matrices at the default
lengths and 60 at the full 2–10 range, including vocabulary. Ordinary scoring
leaves matrix construction to the caller. Duplicate positions retain their
own rows while reusing shared source indexes.

## Deep evidence audit

Use this mode for development and investigation. It walks the unfiltered union
of keys, independently of sorting or page size. It checks ordered word spans,
occurrence links, original forms, phrase boundaries, all valid starts, repeated
positions and empty cells. A contraction or compound can legitimately supply
more than one content occurrence at the same position.

Each row must agree with stored frequencies, raw values, rates per 10 and
25 written words, signed and absolute changes, the count product and all
contribution fields. Summed frequencies must equal eligible occurrences.
Summed products must equal the dot product. Contributions sum to cosine,
points to its percentage, and shares to 100% for a positive dot product.
A zero dot product has no shares. An unavailable cosine has no contributions.

The audit can be expensive on many distinct terms or long n-gram ranges.
It builds individual evidence rows as it walks the keys and keeps temporary
numeric values for accurate summation. Ordinary scoring and standard checking
do not enumerate evidence pages. Separate regression tests exercise queries,
pagination, reordering and cross-run independence.

## Regression suite

Run `python -m unittest discover -s tests` with the project environment active.
Tests use worked examples, fixed-seed generated passages, independent counts
and dense vectors, corrupted reports and full English preprocessing.
The [benchmark suite](similarity-benchmarks.md) uses controlled clocks in
automated tests so machine speed cannot determine whether a test passes.
