# Comparing passages in Python

Use `analysis.pipeline.compare` or `analysis.pipeline.safe_compare` to run [preprocessing](preprocessing.md),
[statistics](statistics.md) and [similarity](similarity.md) in order.
The engine accepts the original texts in display order. The caller keeps names,
user-supplied categories, account details and run identifiers separate.

## Read a comparison

```python
from analysis.pipeline import compare

outcome = compare(["Cats chase mice.", "Cats chase birds."])
for issue in outcome.errors + outcome.warnings:
    print(issue.passage_number, issue.code, issue.message)

result = outcome.result
if result is not None:
    pair = result.similarity.pair(0, 1)
    print(result.total_word_count, result.pair_count)  # 6 1
    print(pair.wording.jaccard.value)                  # 0.5
    print(pair.phrases.at(2).jaccard.value)            # 1/3
    print(result.analysis_version)
```

Both entry points use the same pipeline and immutable `AnalysisOutcome`.
Use `is_successful`, `has_errors` and `has_warnings` to inspect the outcome.
A blocking error leaves `result` as `None` and prevents scoring. Warnings can
accompany either outcome. For example, two short passages can still be compared.
Issue positions start at 1 and a run-wide issue has position `None`. Pair
indices start at 0. An unavailable score has a `None` value and a reason.
Keep it distinct from zero overlap.

## Configure a call

```python
from analysis.analysis_config import AnalysisConfig
from analysis.ngrams import DiscoveryConfig
from analysis.pipeline import compare
from analysis.validation import ValidationLimits

settings = AnalysisConfig(
    limits=ValidationLimits(short_word_count=10),
    window_size=15,
    discovery=DiscoveryConfig(min_n=2, max_n=4),
)
outcome = compare(("Green tea helps.", "We like green tea."), config=settings)
```

| Setting | Default | Behaviour |
| --- | --- | --- |
| Texts | 2 to 6 | Supply a list or tuple of strings. A list is snapshotted before validation. |
| Character limits | 50,000 per passage and 150,000 total | Original whitespace and repeated positions count. |
| Short passage threshold | 25 words | Fewer words produce a warning. |
| MATTR window | 25 words | A positive integer controls moving-average lexical diversity. |
| Phrase lengths | 2 to 5 | Inclusive bounds within 2 to 10 apply to discovery and scoring. |

Use the same configuration for every passage in a comparison. Invalid settings
raise an exception before processing. Changing rate units, pagination, sorting
or highlights is a display operation and requires no new analysis.

## Inspect the result

| Field on `result` | Contents |
| --- | --- |
| `preprocessing` | Processed passages, original texts, positions, warnings and versions |
| `statistics` | Per-passage measurements and shared phrase discovery |
| `similarity` | Ordered pair results, matrix methods and evidence queries |
| `metadata.config` | Effective validation, vocabulary window and discovery settings |
| `metadata.analysis_version` | Overall analysis rules, initially `1.0.0` |
| `metadata.preprocessing` | Preprocessing, spaCy, English model, linguistic and punctuation versions |
| `metadata.statistics` | Statistics, phrase catalogue, patterns and extended phrase bounds |
| `metadata.similarity` | Similarity version and the underlying statistics metadata |

Record the overall version together with the component versions and settings.
Review the overall version when rules, model versions or formulas change.
The analysis version is independent of any future storage format.

The result provides `passage_count`, `unique_passage_count`, `pair_count`,
`total_character_count` and `total_word_count`. Exact duplicate texts share
calculations within a run. For inputs A, B, A there are three positions,
two distinct texts and three pairs. Totals count every position.

The in-memory result references the original stages and their indexes. Request
matrices and evidence pages when needed. The result contains private source
text. Avoid logging it or recursively converting the whole object to JSON.

## Diagnostics

Validation always runs. Pass `check=True` to run the standard checks within
each stage and verify that texts, settings, indexes and pairs agree across
stages. To inspect all evidence separately, use the
[similarity audit](similarity-consistency.md) on a completed result.
A failed stage stops the comparison. Later stages do not run, and neither
entry point returns a partial result.

## Application error handling

Use `compare()` for debugging. It preserves stage exceptions and their causes.
Use `safe_compare()` for the application. It converts ordinary processing
exceptions to a structured failure, leaving validation and scoring unchanged.

```python
from analysis.pipeline import safe_compare

outcome = safe_compare(["Cats chase mice.", "Cats chase birds."])
if outcome.result is not None:
    print(outcome.result.pair_count)
elif outcome.failure is not None:
    print(outcome.failure.message)
    if outcome.failure.retryable:
        print("You can retry this comparison.")
else:
    for issue in outcome.errors:
        print(issue.passage_number, issue.message)
```

| Outcome | Result | Errors | Warnings | Failure |
| --- | --- | --- | --- | --- |
| Completed | Full result | Empty | Allowed | None |
| Invalid submission | None | Validation issues | Allowed | None |
| Processing failure | None | Empty | Empty | One `AnalysisFailure` |

`has_errors` covers both unsuccessful outcomes. Use `has_validation_errors`
and `has_failure` to distinguish them. An unavailable metric can still belong
to a completed result. A validation issue identifies an input to correct.
A processing failure identifies an operation that could not finish.

### Failure codes

| Code | Meaning |
| --- | --- |
| `validation_failed` | The validator itself failed. |
| `model_unavailable` | The English model could not be obtained. |
| `preprocessing_failed` | Preparing the passage or its warnings failed. |
| `statistics_failed` | Passage or run statistics failed. |
| `similarity_failed` | Scoring or comparing pairs failed. |
| `assembly_failed` | Constructing metadata or the final result failed. |
| `consistency_failed` | A requested consistency check failed. |
| `temporary_failure` | An explicit transient error or timeout was raised. |
| `unexpected_failure` | An assertion or unexpected attribute access failed. |

The `stage` identifies the operation. The optional `passage_number` is
one-based. A missing model affects the whole run. Only `temporary_failure`
sets `retryable`. This requires `TimeoutError` or `TemporaryAnalysisError`
in the explicit exception chain. Consistency failures always block retry.
No retries, deadlines or background jobs are scheduled by the engine.

Keep editable input in the caller and persist only a completed result. For a
retry, call the function again with the original texts and settings. Each call
builds fresh passage and comparison data. The loaded English model can be reused.
Invalid configuration and non-boolean check flags raise for both entry points.
Process interruptions, memory exhaustion and recursion errors also propagate.

### Diagnostics and privacy

Display `failure.message` to the user. For internal diagnostics,
`failure.diagnostics()` supplies the code, stage, passage number, exception
category and analysis version. The engine does not log them automatically.
The category is selected from a fixed list and can be broader than the original
type. The failure retains no source text, raw exception, path or traceback.
Keep strict-mode exceptions and their chained causes private.

## Automated tests

Run `python -m unittest discover -s tests` from the project root with the
English model installed. The pipeline tests also compare the unified call to
the three existing functions under default and custom settings.
