# Descriptive statistics

Phases 4 and 5 consume [processed passages](preprocessing.md). They report measurements
for each input in order. A user's optional category has no effect on the numbers.
A high frequency describes this sample and carries no authorship judgement.

For grammar, phrases, highlights and the inputs for pairwise comparison, see
[linguistic statistics](linguistic-statistics.md). See also
[consistency checks](statistics-consistency.md) and [benchmarks](statistics-benchmarks.md).

## Public interface

```python
from analysis.run import prepare_run
from analysis.descriptive import calculate_run_statistics
from analysis.measures import format_metric

run = prepare_run(["Green, red and blue.", "Green and blue."], check=True)
if run.is_valid:
    report = calculate_run_statistics(run, check=True)
    for p, s in zip(run.passages, report.passages, strict=True):
        commas = s.punctuation.prose
        print(s.lengths.word_count, commas.count("comma"))
        print(format_metric(commas.rate("comma", 25)))
        print([span.extract(p.original_text) for span in commas.spans("comma")])
```

- `calculate_passage_statistics(passage, *, window_size=25, discovery=DiscoveryConfig(), check=False)` returns
  a frozen `PassageStatistics` for one prepared passage.
- `calculate_run_statistics(run, *, window_size=25, discovery=DiscoveryConfig(), check=False)` returns a frozen
  `RunStatistics` with `passages`, `passage_count`, `discovery` and `metadata`. Reject invalid
  submissions before calculating statistics. Keep the source run for warnings
  and original text. Shared passage objects reuse one result within the call.
- The window size is a positive integer in eligible terms. Both vocabulary
  views use that size. The frequency display unit is independent of this setting.
- Import `DiscoveryConfig` from `analysis.ngrams` to override the inclusive
  range of automatic phrase lengths. Use the same settings for every passage
  in a run. The default is 2–5 words. The supported range is 2–10 words.

Processing counts original characters and aligned words, sentences and paragraphs.
The two vocabulary summaries use existing term streams. Writing habits, spelling,
numerical summaries and punctuation use the original spans and classifications.
No stage here loads a model, runs the recognisers again or accesses a database.

## Result reference

For Phase 5, use `s.grammar`, `s.phrases` and `s.discovery` for one passage.
Use `report.phrase_rows()`, `report.phrase_rows("patterns")` and
`report.discovery` for aligned columns across a run.

Each row starts at a single result `s`. Use the linked references for complete
field definitions and examples.

| Measurement | Field or expression | Unit or population |
| --- | --- | --- |
| Characters | `lengths.character_count` | Python string length including spaces |
| Written words | `lengths.word_count` | All written words including excluded ones |
| Mean word length | `lengths.average_word_length` | Original characters per written word |
| Sentence length | `sentences.words_per_sentence` | Distribution in written words |
| Paragraph length | `paragraphs.words_per_paragraph` | Distribution in written words |
| Distinct words | `vocabulary.wording.distinct_terms` | Distinct wording forms |
| Content frequency | `vocabulary.content.entries` | Occurrences with original word indices |
| Diversity | `vocabulary.wording.ttr` | 100 × distinct / eligible terms |
| Repetition | `vocabulary.wording.repetition_rate` | 100 × additional occurrences / eligible terms |
| Moving diversity | `vocabulary.content.mattr.mean` | Mean TTR across full sliding windows |
| Contractions | `writing_habits.counts.count("contraction")` | Confirmed and ambiguous occurrences |
| Case and lists | `formatting.case`, `formatting.list_items` | Eligible cased words and marked items |
| British spellings | `spelling.british_percentage` | Share of recognised spelling occurrences |
| Numerical expressions | `numerical.expression_count` | One count per accepted expression |
| Number forms | `numerical.representations.share("digits")` | Share of independent numbers |
| Commas | `punctuation.prose.count("comma")` | Prose occurrences |
| Parentheses | `punctuation.pairs.brackets.count("parenthesis")` | Matched pairs |
| Endings | `punctuation.sentence_endings` | One observation per recognised sentence |

- [Length, structure and calculations](descriptive-statistics.md) covers bands,
  population standard deviation and unassigned words.
- [Vocabulary](vocabulary-statistics.md) covers ranked terms, concentration,
  repeated terms and lexical diversity for both views.
- [Writing statistics](writing-statistics.md) covers formatting, spelling,
  numerical expressions, punctuation, evidence tables and denominators.
- [Punctuation classification](punctuation.md) explains the three views.

## Rates, unavailable values and evidence

Use `table.rate(label, unit)` or `entry.rate(unit)` for occurrence frequencies.
Units are `"raw"`, `10` and `25`. The scaled value is occurrences × unit divided
by all written words. Display the underlying counts alongside these rates.

| Words | Commas | Per 10 | Per 25 |
| ---: | ---: | ---: | ---: |
| 50 | 4 | 0.8 | 2 |
| 100 | 8 | 0.8 | 2 |

Unit changes read the existing result. Keep totals, distinct counts, averages
and percentages in their own units. Percentages are on a 0–100 scale. Zero
hits with a positive denominator give 0. Zero denominators and missing full
MATTR windows give `None`. Only use `format_metric` at display time. It renders
`None` as N/A and formats floats to two places.

A larger TTR means a larger proportion of distinct terms in this sample. It can
depend on text length. Compare MATTR values with matching window sizes and term
views. Short texts can make a single occurrence dominate a rate.

Word indices start at zero and refer to `p.words`. Use `p.words[i].span`
for vocabulary entries. Occurrence tables provide `spans(label)` directly.
The end offset is exclusive. Use the exact original Python string for extraction.
A compound can contribute multiple terms at one source position. Keep repeated
positions for frequencies even if the display highlights a span only once.
When implementing browser highlights, account for the difference between Python
code point indices and JavaScript UTF-16 offsets.

Numerical attributes overlap. A currency amount can also include a decimal and
thousands separator. A range counts once and its endpoints stay out of the
representation percentages. A bare `10:30` remains ambiguous while `15:30`
is a time. A sequence like `?!` can contribute two raw marks and one ending.

## Versioning and diagnostics

Statistics version `1.4.0` adds `phrase_version`, `pattern_version`, `min_extended`
and `max_extended` to `metadata`. The two extended bounds describe the fixed
search policy. The configurable N-gram bounds are in `metadata.discovery`.
Use `dataclasses.asdict(report.metadata)` to obtain a snapshot of the calculation
settings. The full report contains read-only indexes and references to the source.
Keep that report in memory and export only the fields a client needs.
Record `metadata.window_size` and `metadata.preprocessing` alongside it. The
latter carries preprocessing, model, spaCy, linguistic and punctuation versions.
Hand-labelled fixtures may omit pipeline versions. Bump the statistics version
when changing published counting rules, formula meanings or result compatibility.
Changing a display unit leaves this metadata unchanged.

`prepare_run(check=True)` checks preprocessing. The separate statistics
`check=True` validates source alignment, counts, occurrence positions,
denominators, MATTR, grouped punctuation, numerical exclusions, versions and
duplicate reuse. Independent checks also cover grammar populations, phrase windows,
intersections and extended matching evidence. Checks entail extra work and are off by default. For an
existing report, call `check_passage_statistics(p, s)` or
`check_run_statistics(run, report)` from `analysis.statistics_consistency`.

Invalid runs and invalid windows raise `ValueError`. A failed diagnostic raises
`StatisticsConsistencyError`. Unexpected run calculation failures raise
`StatisticsError` with a one-based `passage_number`. Keep chained exceptions
internal. Public messages omit passage contents.

## Verification

Run `python -m unittest discover -s tests`. Regression fixtures provide
independent expected results. Corruption tests deliberately alter counts and
locations. Pipeline tests require the existing English model and exercise the
comma example above, numerical ambiguity and reuse. See the
[benchmark guide](statistics-benchmarks.md) for performance measurements.
