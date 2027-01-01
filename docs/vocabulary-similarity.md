# Vocabulary Jaccard and directional coverage

Use `report.pair(i, j).wording` or `report.pair(i, j).content` from the
[similarity interface](similarity.md). Each uses the complete vocabulary of
its own view. Wording retains grammatical words and written forms. Content
uses existing aligned terms, including stop-word filtering, supported spelling
equivalences, lemmatisation and eligible compound or contraction expansion.
No extra tokenisation or filtering occurs during scoring.

## Definitions

Let A and B be the distinct terms in the first and second passages of a pair.
Let a and b be their sizes and s the number of shared terms. The union has
a + b − s terms. Terms present only in other submitted passages never enter
this denominator.

| Field | Value when both inputs have terms |
| --- | --- |
| `first_count`, `second_count` | a and b |
| `shared_count`, `union_count` | s and a + b − s |
| `first_only_count`, `second_only_count` | a − s and b − s |
| `jaccard.value` | s / (a + b − s) |
| `first_coverage.value` | s / a |
| `second_coverage.value` | s / b |

For “Cats chase mice” and “Cats chase mice while dogs play outside”, the
wording sets have sizes 3 and 7. All three original terms appear in the
expansion. Jaccard is 3/7 (42.86%). Coverage is 100% for the shorter source
and 42.86% for the longer source. Reversing the pair swaps the coverage values.

“Apple apple apple apple banana” and “Apple banana banana banana banana”
both contain the same two distinct terms. Their Jaccard similarity is 100%.
Their [cosine similarity](cosine-similarity.md) is 47.06% because the two
terms occur in different proportions. Word order has no effect on these scores.

## Availability of Jaccard and coverage

Each score exposes `value`, `percentage`, `available` and `reason`. Keep the
unrounded fraction internally. Round the percentage only for display.

| Situation in this view | Result | Reason |
| --- | --- | --- |
| Two nonempty sets, no common terms | 0% | `None` |
| Equal nonempty sets | 100% | `None` |
| Only the first set is empty | N/A | `no_vocabulary_first` |
| Only the second set is empty | N/A | `no_vocabulary_second` |
| Both sets are empty | N/A | `no_vocabulary_both` |

Jaccard, both coverage scores and cosine are unavailable if either set is empty. Counts
and exclusive evidence remain available. A diagonal with empty vocabulary uses
`no_vocabulary_both`. Use `score.value is None` to distinguish missing input
from a genuine zero. Short nonempty inputs retain their existing warnings.
A passage can have a wording score even when all content terms are excluded.

## Finding and highlighting evidence

```python
from analysis.descriptive import calculate_run_statistics
from analysis.run import prepare_run
from analysis.similarity import calculate_similarity

run = prepare_run(["The cat sat on the mat.", "The dog sat on the rug."])
if run.is_valid:
    result = calculate_similarity(calculate_run_statistics(run))
    view = result.pair(0, 1).wording
    print(view.shared_count, view.union_count)
    for row in view.evidence("shared", offset=0, limit=25):
        print(row.term, row.values(), row.values(25))
        print([s.extract(run.passages[0].original_text) for s in row.first.spans])
    print(view.term("cat").values())
```

These texts share three distinct wording terms out of seven. The first
evidence row is “the” with counts (2, 2). The term “cat” has counts (1, 0).

- `evidence()` defaults to shared terms. Select `"first_only"` or `"second_only"`
  for exclusive terms. Results sort by decreasing combined frequency, then
  case-insensitive alphabetical order and exact key. Offset starts at zero.
  The default page size is 25. Pagination never changes a score.
- `term(key)` accepts an exact vocabulary key in this view. It raises
  `KeyError` if the term occurs in neither passage.
- `row.values()` gives raw counts. Use 10 or 25 for rates per that many
  written words in each passage, including excluded words in the denominator.
  An absent term has count zero. A rate with zero written words is unavailable.
- `row.first` and `row.second` expose `count`, `rate()`, `word_indices`,
  `original_forms` as spelling/count pairs and `spans`. Extract spans against
  the corresponding unchanged original string. The end offset is exclusive.
  A content term can highlight an entire original compound or contraction.
  Repeated positions count separately even if the display merges their highlights.
