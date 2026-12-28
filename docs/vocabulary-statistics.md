# Phase 4B · Vocabulary frequency, repetition and lexical diversity

Use the [Phase 4A statistics interface](descriptive-statistics.md) with a
processed passage or a valid run. Both entry points now include vocabulary.

```python
from analysis.descriptive import calculate_run_statistics
from analysis.measures import format_metric
from analysis.run import prepare_run

run = prepare_run(["The cat saw the dog.", "The cats saw two dogs."])
if run.is_valid:
    report = calculate_run_statistics(run)
    for source, stats in zip(run.passages, report.passages, strict=True):
        view = stats.vocabulary.content
        print(format_metric(view.ttr, percent=True))
        print(format_metric(view.mattr.mean, percent=True))
        for entry in view.top(5):
            print(entry.term, entry.frequency, entry.rate(25))
            spans = [source.words[i].span for i in entry.word_indices]
            print([s.extract(source.original_text) for s in spans])
```

## Which terms count?

- `stats.vocabulary.wording` uses each eligible written word's wording field.
  This includes common grammatical words and keeps the original grammatical forms.
- `stats.vocabulary.content` uses the prepared content terms in occurrence order.
  A word may supply zero, one or several terms. See [linguistic processing](linguistic-processing.md).
- No spelling, lemma, stop-word, punctuation or numerical rules are reapplied.
  Calculations run separately for each view. Exact duplicate passages shared
  by the run reuse a single statistical result.

## Frequency tables and highlighting

`entries` holds the complete ranking. Each entry has a one-based `rank`,
`term`, `frequency`, `original_forms` and `word_indices`. Sorting uses descending
frequency, then case-insensitive term order, then exact spelling. Equal-frequency
entries occupy consecutive ranks. The same ordering applies to original forms.

Use `top(k)` for a positive integer limit. Use `entry.rate()` for raw counts or
`entry.rate(10)` and `entry.rate(25)` for relative frequencies. These rates use
the full original written word count, including excluded numbers and references.

Original forms are pairs of exact source spelling and occurrence count. Word
indices are zero-based and refer to the complete written word. For example,
the content term "not" can point to "don't". Two occurrences contributed by
one compound retain two equal word indices. A renderer can highlight that span
once while keeping both occurrences in the frequency table.

## Measures

Let N be the number of eligible occurrences in the selected view and V its
number of distinct terms. Let H be the number used once and D the number used
twice. All proportions are percentages on a 0–100 scale.

| Field | Definition |
| --- | --- |
| total_terms, distinct_terms | N and V |
| highest_frequency | Largest individual occurrence count |
| frequency_distribution | Ascending pairs of frequency and number of distinct terms at that frequency |
| hapax_terms, hapax_count | Terms occurring once, and H |
| dis_legomena_terms, dis_legomena_count | Terms occurring twice, and D |
| terms_used_three_or_more | V − H − D |
| distinct_repeated_terms | V − H |
| repeated_occurrences | N − H, including the first occurrence of every repeated term |
| additional_occurrences | N − V, counting only occurrences after the first |
| ttr | 100 × V / N |
| repetition_rate | 100 × (N − V) / N |
| repeated_vocabulary_proportion | 100 × (V − H) / V |
| hapax_proportion, dis_legomena_proportion | 100 × H / V and 100 × D / V |

For "apple apple apple banana banana orange pear", N is 7 and V is 4.
Two distinct terms repeat, accounting for five occurrences and three
additional uses. TTR is 57.14% and the repetition rate is 42.86%.

`concentrations` returns the results for 1, 5, 10 and 20. Call
`concentration(k)` for any positive integer k. Each result provides
`requested_terms`, `contributing_terms`, `occurrences` and `percentage`.
The percentage divides the selected occurrences by N. For a nonempty view
with fewer than k distinct terms, concentration is 100% and the contributing
term count equals V. Ties at the cutoff follow the ranking.

An empty view has zero counts and empty lists. Its maximum frequency,
proportions and concentration percentages are None. Display these as N/A.

## Moving-average type-token ratio

The default window is 25 eligible terms, with a stride of one. The calculation
uses the original term order and can cross sentence boundaries, paragraph
boundaries and excluded words. These windows measure vocabulary diversity.
Phrase matching has separate boundary rules.

Both statistics entry points accept a keyword argument such as `window_size=10`.
Use the same size across all passages. If only vocabulary is needed, call
`analysis.vocabulary.calculate_vocabulary(passage, window_size=25)`.

- `view.mattr` exposes window_size, window_count, values, minimum, maximum and mean.
- When N is below the window size, window_count is zero and the mean and extrema
  are None. With exactly one window, its TTR equals the overall TTR.
- Window i covers eligible positions i through i + window_size − 1.
  Use `view.window_word_indices(i)` for the contributing source words.
  The complete mapping is `view.occurrence_word_indices`.
- The sliding counter removes outgoing terms when their last occurrence leaves
  the window. The scan takes linear time on average. Retaining the window results
  and occurrence links uses linear space. Building ranked tables also requires sorting.

TTR depends on passage length. MATTR compares local diversity over a fixed
window. These measurements cannot establish writing quality or authorship.

## Automated checks

Run `python -m unittest discover -s tests`. The vocabulary pipeline tests use
the installed English model. The other Phase 4B tests use prepared examples
and seeded random data, including direct recalculation of every test window.
