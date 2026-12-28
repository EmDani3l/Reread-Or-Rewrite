# Phase 4A · Descriptive writing statistics

The entry points in `analysis.descriptive` take prepared Phase 3.7 objects.
They do not load spaCy, change the passages or calculate similarity scores.

```python
from analysis.descriptive import calculate_run_statistics
from analysis.measures import format_metric, relative_frequency
from analysis.punctuation import punctuation_counts
from analysis.run import prepare_run

run = prepare_run(["We read, then write.", "We write after reading."])
if run.is_valid:
    report = calculate_run_statistics(run)
    for passage, stats in zip(run.passages, report.passages, strict=True):
        words = stats.lengths.word_count
        commas = punctuation_counts(passage)["comma"]
        print(words, format_metric(relative_frequency(commas, words, 25)))
```

Use `calculate_passage_statistics(passage)` for a single processed passage.
An invalid run raises ValueError. Warnings alone permit calculations. Shared
passage objects reuse one immutable result within a run, preserving every
position. Use the matching original passage to retrieve spans for highlighting.

## Reading the result

| Path under a PassageStatistics object | Measurement |
| --- | --- |
| lengths.character_count | All original Python string characters, including line endings |
| lengths.character_count_without_whitespace | All characters except those recognised by Python's isspace |
| lengths.word_count | Written words, including recognised numbers and references |
| lengths.average_word_length | Mean length of original written spans |
| lengths.average_word_length_excluding_references | Mean after removing URL and email words |
| lengths.reference_word_indices | Zero-based positions omitted from that second mean |
| lengths.word_lengths | Distribution of word lengths in characters |
| sentences.sentence_count | Number of recognised sentences |
| sentences.average_sentence_length | Mean written words per recognised sentence |
| sentences.words_per_sentence | Sentence length distribution |
| sentences.unassigned_word_count | Written words outside recognised sentences |
| paragraphs.paragraph_count | Number of extracted paragraphs |
| paragraphs.average_paragraph_length | Mean written words per paragraph |
| paragraphs.words_per_paragraph | Paragraph length distribution |
| paragraphs.average_sentences_per_paragraph | Mean recognised sentences per paragraph |
| paragraphs.sentences_per_paragraph | Distribution of sentence counts per paragraph |
| paragraphs.single_sentence_count | Paragraphs containing exactly one recognised sentence |
| paragraphs.single_sentence_percentage | Their share of all paragraphs on a 0–100 scale |

### Length conventions

- Count Unicode code points in the original text. CRLF contributes two characters.
  Accents encoded as separate combining marks may make visually identical words
  differ in length. Use the original spans for matching offsets.
- Internal punctuation, including apostrophes and hyphens, contributes to the
  written span. Surrounding punctuation outside the span does not. A contraction
  remains one written word even when it has multiple grammatical tokens.
- Use stored punctuation roles to locate references. Omit each URL or email
  once from the adjusted mean. The main word total and all rates are unchanged.
- Use the existing sentence and paragraph alignments. A numbered marker
  extracted as a word counts in the raw total. A word without a sentence
  assignment stays outside the sentence distribution. A paragraph with no
  recognised sentence contributes a genuine zero to sentences per paragraph.
- Empty distributions have no mean, median, minimum, maximum or deviation.
  The adjusted word mean is unavailable if every word is a reference.

### Distributions and display bands

Each distribution has `values` in source order and `frequencies` as ascending
(length, count) pairs. It also has `count`, `mean`, `median`, `minimum`, `maximum`
and `standard_deviation`. Population standard deviation uses all N observations.
A single observation has zero deviation. Lengths (6, 6) and (2, 10) both
average 6 words with deviations 0 and 4 respectively.

Index i in a distribution corresponds to word, sentence or paragraph i.
For example, use `passage.sentences[i].extract(passage.original_text)` to
inspect a sentence at position i. Repeated lengths retain separate positions.

| Display field | Inclusive bands |
| --- | --- |
| lengths.word_length_bands | 1–3, 4–6, 7–9, 10–12, 13+ characters |
| sentences.sentence_length_bands | 1–5, 6–10, 11–20, 21–30, 31+ words |

These bands are display choices. Exact lengths remain available for regrouping.

## Rates and percentages

`relative_frequency(count, word_count, unit)` accepts "raw" (default), 10 or
25. The scaled rate is count × unit / written words. Four commas in 50 words
and eight in 100 both give 0.8 per 10 and 2 per 25. A rate can exceed the unit
when multiple marks occur in a single word. Keep totals, averages, distinct
counts and percentages in their own units.

`percentage(part, total)` gives 100 × part / total. A zero denominator gives
None for any scaled rate or share. Zero occurrences with a positive denominator
give zero. Raw counts are available even without a denominator. Negative counts
and unsupported units are invalid.

`format_metric(value)` displays None as N/A, integers as counts, and floating
point results to two decimal places. Use `percent=True` for percentage values.
Only format for presentation. Keep full numeric results for later calculations.

## Automated tests

From the repository root run `python -m unittest discover -s tests`.
The tests in test_descriptive_pipeline.py require the existing English model.
The remaining Phase 4A tests use deterministic observations and original spans.
