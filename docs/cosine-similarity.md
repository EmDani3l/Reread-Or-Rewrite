# Cosine similarity and vocabulary frequencies

Each [comparison](similarity.md) gives separate scores for wording and content.
Wording includes grammatical words. Content uses the existing filtered and
normalised terms. Both scores measure how often the same terms appear.
Neither score establishes meaning, authorship or whether AI was involved.

## What repetition changes

Compare “Apple apple apple apple banana” with “Apple banana banana banana banana”.
Both contain exactly the same two terms, so [Jaccard](vocabulary-similarity.md)
gives 100%. Their frequency profiles differ.

| Term | First count | Second count | Change per 25 words | Count product | Cosine points |
| --- | ---: | ---: | ---: | ---: | ---: |
| apple | 4 | 1 | −15 | 4 | 23.53 |
| banana | 1 | 4 | +15 | 4 | 23.53 |

The dot product is 4 + 4 = 8. Each magnitude is the square root of
4² + 1² = 17. Dividing the dot product by the product of the magnitudes
gives 8/17, or **47.06%**. Each term supplies half of that score.

- Use `view.cosine.value` for the fraction and `view.cosine.percentage` for
  the percentage. Round only for display. Inspect `view.dot_product`,
  `view.first_magnitude` and `view.second_magnitude` for the calculation.
- Proportional nonempty counts score 100% even if one passage is twice as
  long. Reordering terms has no effect. Frequent shared terms can dominate.
  Terms present on just one side increase that side's magnitude.
- Disjoint nonempty vocabularies score zero. Empty vocabulary on either side
  gives the same unavailable reason as Jaccard, including on matrix diagonals.
  Reversing a pair swaps first and second reasons and preserves available scores.
- Each index caches its integer sum of squares and magnitude. Duplicate
  statistics objects reuse both. Each comparison reads the smaller vocabulary
  once to compute the intersection size and integer dot product together.
  No corpus weighting, additional tokenisation or dense vectors are needed.
  Changing a third passage cannot affect an existing pair.

## Finding differences

```python
from analysis.descriptive import calculate_run_statistics
from analysis.frequency_comparison import FrequencyQuery
from analysis.run import prepare_run
from analysis.similarity import calculate_similarity

run = prepare_run(["Red red blue green.", "Red blue."])
if run.is_valid:
    report = calculate_similarity(calculate_run_statistics(run), check=True)
    view = report.pair(0, 1).wording
    print(report.matrix("wording_cosine").percentages)
    query = FrequencyQuery(unit=25, sort="absolute")
    for row in view.frequencies(query):
        print(row.term, row.values(query.unit), row.difference(query.unit),
              row.contribution_points)
```

“Blue” rises by 6.25 occurrences per 25 written words and “green” falls by
6.25. “Red” occurs twice in the first text and once in the second. Both
rates are 12.5 per 25 words, so its rate difference is zero.

The query controls selection and ordering. Pass its unit to the row methods
to display the same measure. `row.values()` retains the raw count default.
`row.difference()` and `row.absolute_difference()` default to 25. Signed
change is **second minus first**. Reversing a pair reverses the sign.
All rates use the full written word count, including excluded words.
One compound can supply several content terms. A zero word count makes
the corresponding rate and rate difference unavailable. Raw counts still work.

| Query option | Default | Choices or rule |
| --- | --- | --- |
| `group` | `"all"` | Union, or `"shared"`, `"first_only"`, `"second_only"` |
| `direction` | `"any"` | `"first"` or `"second"` for the higher side, or `"equal"` |
| `unit` | `25` | `"raw"`, `10`, `25` |
| `min_combined` | `1` | Minimum sum of raw counts |
| `min_difference` | `None` | Minimum absolute change in the selected unit |
| `min_contribution` | `None` | Minimum cosine percentage points, 0 to 100 |
| `sort` | `"absolute"` | Largest absolute change first |
| `offset`, `limit` | `0`, `25` | Skip a nonnegative number of matches and return a positive page size |

Additional orders include `"smallest"` for smallest absolute change,
`"difference_asc"` and `"difference_desc"` for signed changes, `"first"`
and `"second"` for descending side frequencies, `"combined"` for descending
total counts, `"contribution"` for descending points and `"alphabetical"`.
Ties use case-folded then exact keys. Unavailable sort values come last.
Minimums are inclusive. A required comparison excludes unavailable values.
Filtering precedes paging. Only returned rows need highlighting evidence.
No presentation option changes a score.

## Explaining each term

Use `view.term(key)`, `view.evidence()` or `view.frequencies(query)` for the
same row fields, including original forms, word positions and source spans.

| Field | Calculation | Sum over the complete vocabulary union |
| --- | --- | --- |
| `product` | First count × second count | Dot product |
| `contribution` | Product divided by both magnitudes | Cosine fraction |
| `contribution_points` | 100 × contribution | Cosine percentage |
| `contribution_share` | 100 × product / dot product | 100% when the dot product is positive |

Contributions describe the current score. Removing a word also changes the
magnitudes, so its contribution cannot predict the score after deletion.
For disjoint nonempty inputs, contributions are zero and shares are unavailable.
An unavailable cosine has no contributions or shares. Use all unrounded rows
when checking totals, allowing for floating-point precision.
