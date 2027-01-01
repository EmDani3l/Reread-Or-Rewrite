# Phrase and n-gram similarity

Use [the similarity report](similarity.md) to compare two passages at a time.
An n-gram is an eligible sequence of n consecutive written words. Every score
belongs to one length, view and pair of submitted positions.

## Example

```python
from analysis.descriptive import calculate_run_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.ngrams import DiscoveryConfig
from analysis.run import prepare_run
from analysis.similarity import calculate_similarity

texts = ["Cats chase mice.", "Cats chase birds.", "Dogs chase birds."]
run = prepare_run(texts, check=True)
if run.is_valid:
    stats = calculate_run_statistics(run, discovery=DiscoveryConfig(2, 5))
    report = calculate_similarity(stats, check=True)
    pair = report.pair(0, 1)
    bigrams = pair.phrases.at(2)
    print(bigrams.jaccard.percentage, bigrams.cosine.percentage)
    print(bigrams.first.total, bigrams.first_count)
    row = bigrams.phrase(("cats", "chase"))
    print(row.values(), [s.extract(texts[0]) for s in row.first.spans])
    query = FrequencyQuery(unit=25, sort="contribution", limit=25)
    for item in bigrams.frequencies(query):
        print(item.key, item.values(query.unit), item.difference(query.unit),
              item.contribution_points)
    print(report.phrase_matrix(2, view="normalised", metric="coverage").percentages)
```

Texts 1 and 2 each have two bigrams. “Cats chase” is shared, “chase mice”
occurs only in the first and “chase birds” only in the second. The third
text has no effect on that pair. Jaccard is 1/3, cosine is 1/2 and both
directions of coverage are 1/2. Trigram overlap is 0%. Four-word overlap
is unavailable because neither text has a four-word sequence.

## Which phrases count

The [discovery configuration](automatic-phrase-discovery.md) sets a single
inclusive range from 2 to 10 words. The default is 2 through 5.
Use `DiscoveryConfig(3, 3)` for trigrams alone. Requesting an unconfigured length
or unknown view raises `ValueError`. Keep each length's results separate.

- `wording` compares existing written keys, including case and typographic
  normalisation. `normalised` also applies supported spelling equivalences and
  eligible lemmas. Both preserve accents, stop words and written-word boundaries.
  A compound or contraction occupies a single position.
- Follow the existing sentence, paragraph, list, punctuation, number, reference
  and exclusion boundaries. Removing a word cannot join its neighbours.
- Count every eligible start. “Go go go go” supplies three overlapping bigrams
  and one distinct bigram. Include singletons and nested phrases.
- Predefined phrases and sentence patterns have independent statistics.
  For maximal wording matches of 6–50 words use `stats.discovery.longest_shared(i, j)`.
  These matches remain separate from the fixed-length scores. The existing cap
  and continuation rules still apply.

## Reading one pair

Let A and B be the distinct phrase sets for the first and second passages and
s their intersection size. For key k let x and y be its raw counts, using zero
for an absent phrase. Include every key present in either passage.

| Field | Meaning |
| --- | --- |
| `first.total`, `second.total` | Eligible occurrences, including overlaps |
| `first_count`, `second_count` | Distinct counts a and b |
| `shared_count`, `union_count` | s and a + b − s |
| `first_only_count`, `second_only_count` | a − s and b − s |
| `jaccard.value` | s / (a + b − s) |
| `first_coverage.value`, `second_coverage.value` | s / a and s / b |
| `dot_product` | Sum of x × y across keys |
| `first_magnitude`, `second_magnitude` | Square roots of the sums of squared counts |
| `cosine.value` | Dot product divided by the product of the magnitudes |

For “The quick brown fox jumps over the lazy dog” and “The lazy dog jumps
over the quick brown fox”, both vocabulary scores are 100% in the wording view.
The longer phrases reveal how much the order changed.

| Words | Shared | Union | Wording Jaccard |
| ---: | ---: | ---: | ---: |
| 2 | 7 | 9 | 77.78% |
| 3 | 4 | 10 | 40.00% |
| 4 | 1 | 11 | 9.09% |
| 5 | 0 | 10 | 0.00% |

Repeated phrases can affect cosine even with 100% Jaccard. For example, if the
only two bigrams have counts (4, 1) and (1, 4) across two texts, the dot product
is 8 and both squared magnitudes are 17. Cosine is 8/17 or 47.06%.

## Availability and matrices

Each score exposes `value`, `percentage`, `available` and `reason`. Round for
display only. Keep eligible totals visible when interpreting very small samples.
Even one eligible sequence per side is sufficient to compare.

| Eligible sequences | Result for all metrics |
| --- | --- |
| Present on both sides with no overlap | 0% |
| Missing from first | N/A with `no_ngrams_first` |
| Missing from second | N/A with `no_ngrams_second` |
| Missing from both | N/A with `no_ngrams_both` |

`report.phrase_matrix(n, view="wording", metric="jaccard")` returns a matrix
with `cell(i, j)`, `values` and `percentages` in submission order. Select
`"jaccard"`, `"cosine"` or `"coverage"`. Coverage uses the row as source.
Eligible diagonal cells score 100%, otherwise the reason is `no_ngrams_both`.
Reversing a pair swaps coverage, evidence and first/second reasons.
Jaccard and cosine values are symmetric.

## Inspecting evidence

- `phrase(key)` takes the exact tuple of keys for the selected view and length.
  A phrase absent from both passages raises `KeyError`.
- `evidence()` shows shared phrases by descending combined count. Choose
  `"first_only"` or `"second_only"` for pair-specific differences.
- `frequencies()` shows the union, largest absolute rate difference first.
  The default page contains up to 25 phrases. Use the same
  [frequency query options](cosine-similarity.md) as vocabulary comparisons.
  Sort ties use case-folded then exact word tuples. Filtering precedes pagination.
- `row.values()` returns raw counts. Rates per 10 or 25 use all written words
  in each passage. Signed differences are second minus first and default to
  per 25 words. A zero written-word denominator makes that rate unavailable.
- `row.first` and `row.second` expose counts, original forms, starts, word
  indices, sentence indices and character spans. Extract spans from the
  corresponding original text. All indices are zero-based and span ends exclusive.
- Over the complete union, `contribution` sums to cosine and `contribution_points`
  sums to its percentage, subject to floating-point precision. `contribution_share`
  gives a percentage of the dot product when positive. For disjoint eligible
  inputs contributions are zero and shares unavailable. Missing cosine makes
  both contributions and shares unavailable.

## Computation and checks

The scorer reuses Phase 5 positions and pair counts. It caches magnitudes and
comparison results by index identity within a run. Duplicate submissions keep
their positions. A shared wording and normalised index needs one calculation.
The smaller index supplies the dot product traversal when overlap exists.
Matrices and evidence read stored results. Display settings, passage labels
and discovery filters never change scores.

Supply a complete statistics report with its matching discovery tables.
`check=True` independently verifies counts, magnitudes, scores, unavailable
reasons and matrix orientation against the source indexes. These checks do
extra work and never run the language model. Use the statistics checks to
verify the underlying phrase extraction.
