# Preprocessing 1.0.0

Use `analysis.run.prepare_run` to prepare an ordered list or tuple of English
passages. The result supplies source positions, counts and comparison terms for
later statistics. Preprocessing does not write to a database or calculate scores.

```python
from analysis.run import PreprocessingError, prepare_run

try:
    run = prepare_run(["We don't agree.", "We do not agree."])
except PreprocessingError as exc:
    print(str(exc))
else:
    for issue in run.errors + run.warnings:
        print(issue.passage_number, issue.code, issue.message)
    if run.is_valid:
        for passage in run.passages:
            print(passage.wording_terms, passage.content_terms)
```

Use `analysis.preprocessing.prepare_passage(text)` for one text when testing
individual processing stages. It bypasses submission limits and run warnings.
Names, notes and category labels stay outside both interfaces.

## Run behaviour

1. Validate the complete submission before invoking the English pipeline.
2. For each distinct original string, extract written words, recognise references
   and numerical expressions, segment paragraphs and sentences, and align
   grammatical tokens. Derive linguistic terms and classify punctuation.
3. Check that the source text and component versions are consistent. With
   `check=True`, also run the structural diagnostics once per distinct text.
4. Restore every original position and attach passage warnings. An exact
   duplicate reuses its immutable result only within this call. Case, spacing,
   line endings and punctuation differences count as distinct inputs.

`ProcessedRun` contains ordered `passages`, `errors`, `warnings` and `versions`.
Use `is_valid`, `has_errors` and `has_warnings` for control flow. The properties
`passage_count`, `total_word_count` and `total_character_count` include repeated
positions. Invalid submissions have no processed passages, zero totals and no
component versions. Their validation messages remain available.

## Validation and recovery

Default limits allow 2–6 passages, 50,000 characters each and 150,000 total.
Counts include the original spaces and line breaks. Supply a ValidationLimits
instance as the second argument to override limits for one run.

Blocking codes are `invalid_run`, `passage_count`, `invalid_type`, `empty`,
`no_text`, `too_long` and `total_too_long`. Every Issue carries a stable code,
message and one-based passage number. A missing number means the whole run.
Display the issues and keep the inputs available for editing.

| Warning | Interpretation |
| --- | --- |
| duplicate | Identical original text appeared earlier. Both positions are retained. |
| short | Fewer than 25 written words by default. Rates may vary considerably. |
| numbers_only | Numerical expressions cover the written content after list numbering is ignored. Vocabulary scores are unavailable. |
| no_vocabulary | No eligible wording terms remain, for example an address-only passage. |
| no_content | Wording is available but no content terms remain. |
| no_sentences | The completed passage has no eligible sentence for sentence statistics. |

Run-level warnings use `analysis.run_warnings.completed_passage_warnings`.
It calls the existing passage validator, accounts for structural list numbering
and checks sentence availability after punctuation processing.

A passage receives at most one of the three vocabulary warnings. Other warnings
can coexist. Validation warnings come first, followed by warnings in passage
order. Unavailable metrics should display N/A with a reason.

A failed processing step raises `PreprocessingError`. No partial run is returned.
Only the exception's public message and passage number are intended for display.
The chained exception can contain input data. Keep it out of user-facing
responses and ordinary logs.

## Reading a processed passage

- All character spans are zero-based offsets in the original Python string,
  with an exclusive end. Use `span.extract(passage.original_text)`. Convert
  offsets before using JavaScript UTF-16 string indices for highlighting.
- Use written words for length and frequency denominators. Each word has one
  classification and one alignment to zero or more non-space linguistic tokens.
  Token, sentence and paragraph indices start at zero.
- Ordinary and special numbers retain their original spans. The numerical
  analysis contains the accepted expressions. Selected numerical spans,
  references and list markers remain excluded from vocabulary comparisons.
- A word with `wording=None` breaks an exact phrase. A stop word may retain
  wording and have no content terms. Use the original word sequence for
  phrase boundaries. Flattened term lists omit the gaps.
- Use punctuation marks for source characters, sequences for grouped marks
  and pairs for quotation or bracket boundaries. Unmatched endpoints can be None.

Further details are in [word extraction](word-extraction.md),
[normalisation](word-normalisation.md), [text structure](text-structure.md),
[linguistic processing](linguistic-processing.md), [punctuation](punctuation.md)
and [metric definitions](metrics.md). English model predictions, ambiguous
contractions, number boundaries and quotation pairing can vary with context.
The application does not infer authorship.

## Versions and diagnostics

`run.preprocessing_version` is independent of the development phase number.
A valid run also records `run.versions.spacy`, `.model`, `.linguistic` and
`.punctuation`. Bump the preprocessing version when processing rules change.
The later storage layer should preserve original results and versions. A
duplicated run uses the rules installed when the new comparison is submitted.

`prepare_run(texts, check=True)` checks span bounds and ordering, alignment
indices, exclusions, numerical overlap, punctuation endpoints and component
versions. To diagnose an existing passage directly, use
`analysis.consistency.check_consistency(passage, original_text)`. It raises
ValueError at the first broken invariant. Neither check reruns the language model.

## Automated checks and optional timings

From the repository root with the English model installed, run:

```powershell
python -m unittest discover -s tests
python -m benchmarks.preprocessing
python -m benchmarks.preprocessing --case duplicates --repeat 3
```

The benchmark separates first-use model loading from subsequent timings. It
covers short and medium texts, six passages, both character limits, exact
duplicates, numbers and punctuation. It reports elapsed seconds without
enforcing machine-specific limits. Use the same versions and hardware to
compare timings. The benchmark is separate from the standard test suite.
