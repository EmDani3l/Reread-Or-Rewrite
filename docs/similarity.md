# Similarity reports

The similarity report compares [vocabulary](vocabulary-statistics.md) and
[consecutive word sequences](phrase-similarity.md).
It produces scores, evidence and matrices for one [statistics report](statistics.md).
User labels, names, notes and display filters have no influence on the calculation.
An overlap score alone cannot establish shared meaning, quality or authorship.

## Starting a comparison

```python
from dataclasses import asdict

from analysis.descriptive import calculate_run_statistics
from analysis.run import prepare_run
from analysis.similarity import calculate_similarity

run = prepare_run(["Cats chase mice.", "Cats chase birds.", "Dogs chase birds."])
if run.is_valid:
    statistics = calculate_run_statistics(run)
    report = calculate_similarity(statistics, check=True)
    settings = asdict(report.metadata)
    pair = report.pair(0, 1)
    score = pair.wording.jaccard
    print("N/A" if score.percentage is None else f"{score.percentage:.2f}%")
    print(report.matrix("wording_jaccard").percentages)
```

The first pair shares “cats” and “chase” out of four distinct wording terms.
Texts 1 and 3 share only “chase” out of five distinct wording terms, giving
1/5 or 20%. The example prints 50.00% for the first pair and this matrix.

| Source / target | Text 1 | Text 2 | Text 3 |
| --- | ---: | ---: | ---: |
| Text 1 | 100% | 50% | 20% |
| Text 2 | 50% | 100% | 50% |
| Text 3 | 20% | 50% | 100% |

## Ordered inputs and unique pairs

- Submit a completed statistics report with two to six passages under the current
  input limits. The comparison reuses existing terms, frequencies and source spans.
  Preparation and the English model run before this step.
- `report.passage_count` includes duplicate positions. The `pairs` tuple has
  n(n − 1)/2 items in ascending index order. Six inputs produce 15 comparisons.
  Each item has `positions.first`, `positions.second`, `wording`, `content` and `phrases`.
- Use zero-based indices. `report.pair(1, 0)` reorients the existing comparison,
  including vocabulary and phrase evidence, signed differences, coverage and missing-input reasons.
  Pair lookup rejects equal indices, negative indices, booleans and out-of-range indices.
- Duplicate statistics objects share their vocabulary lookups. They keep separate
  matrix rows and columns. Each pair uses the same calculations regardless of labels.
- `report.metadata.similarity_version` identifies the scoring policy. Phase 6D retains
  1.2.0. `report.metadata.statistics` retains the statistics settings and preprocessing
  versions. Store metadata separately from future presentation preferences.

## Vocabulary matrix selection

| Metric | Cell at row i and column j |
| --- | --- |
| `wording_jaccard` | Distinct wording intersection divided by pair union |
| `content_jaccard` | Distinct content intersection divided by pair union |
| `wording_coverage` | Fraction of i's wording terms also present in j |
| `content_coverage` | Fraction of i's content terms also present in j |
| `wording_cosine` | Cosine of the raw wording counts |
| `content_cosine` | Cosine of the raw content counts |

`matrix.cell(i, j)` returns a score with its availability reason. `matrix.values`
contains fractions and `matrix.percentages` contains percentages. Both are tuples
of rows with `None` for unavailable entries. The diagonal is 1 for eligible views
and unavailable for empty views. A matrix reads stored comparisons. It never
recomputes intersections. Scores for the two views remain separate.

See [vocabulary similarity](vocabulary-similarity.md) for worked examples,
directional coverage, evidence and the missing-vocabulary policy. See
[cosine and frequency comparisons](cosine-similarity.md) for the effects of
repetition and how to find the largest differences between texts.

## Phrase comparisons

Select a length with `pair.phrases.at(2)` for wording or
`pair.phrases.at(2, "normalised")` for normalised bigrams. In the example
above, texts 1 and 2 share “cats chase” out of three distinct bigrams.
Their bigram Jaccard score is 33.33%. Their trigrams have no overlap.
Four-word sequences are unavailable in both texts.

Use `report.phrase_matrix(2, view="wording", metric="jaccard")` for all
positions. Each configured length has separate Jaccard, cosine and
directional coverage matrices in both views. See [phrase similarity](phrase-similarity.md)
for eligible sequences, per-pair frequencies and highlighting.

## Interpretation and integration

| Metric | What it captures | Limitation |
| --- | --- | --- |
| Vocabulary Jaccard | Shared distinct terms | Ignores repetition and order |
| Vocabulary cosine | Relative frequency patterns | Ignores sequence order |
| Phrase Jaccard | Shared consecutive wording | Sensitive to rearrangement |
| Phrase cosine | Relative frequency of sequences | Common expressions can dominate |
| Coverage | Fraction of source keys retained | Depends on the direction |
| Normalised phrase scores | Shared sequences after supported spelling and lemma rules | Cannot establish equivalent meaning |

Use each percentage separately. These scores are descriptive measures.
They cannot establish authorship, AI involvement, originality or factual agreement.
Longer sequences are sensitive to small edits. Show the eligible counts when
interpreting short passages. A single shared phrase can give 100% on very little
evidence. Names, categories and notes stay outside the analysis inputs.

The scorer uses the Python standard library and existing sparse indexes.
No scikit-learn dependency is needed for similarity. Supply a complete
statistics report with its matching discovery tables. Scoring and reading
results never invoke the language model. The report holds references to
in-memory inputs, so any future storage format should preserve the original
settings and avoid copying every source object into every pair.

## Verification and performance

Use `calculate_similarity(statistics, check=True)` for standard diagnostics.
Use `check_similarity(statistics, report, evidence=True)` from
`analysis.similarity_consistency` for a full audit including evidence rows.
See [consistency checks](similarity-consistency.md) and the
[similarity benchmark](similarity-benchmarks.md). Run
`python -m unittest discover -s tests` from the repository root.

Phase 6D retains preprocessing 1.0.0, statistics 1.4.0 and similarity 1.2.0.
The unified analysis entry point, storage format and overall analysis version
remain separate Phase 7 decisions.
