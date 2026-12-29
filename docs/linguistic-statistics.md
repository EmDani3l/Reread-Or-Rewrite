# Linguistic statistics

Phase 5D completes the [statistics interface](statistics.md) at version 1.4.0.
One prepared run supplies all measurements. Keep the original input order
when displaying names and user-chosen labels. Labels have no role in analysis.

## A comparison with three passages

```python
from dataclasses import asdict

from analysis.descriptive import calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.phrase_filters import PhraseQuery
from analysis.run import prepare_run

run = prepare_run(["Cats chase mice.", "Cats chase birds.", "Dogs chase birds."])
if run.is_valid:
    report = calculate_run_statistics(run, discovery=DiscoveryConfig(2, 5), check=True)
    settings = asdict(report.metadata)
    first = report.passages[0]
    print(first.grammar.parts.pos.counts)
    table = report.discovery.at(2)
    print(table.union, table.shared, table.shared_count(0, 1))
    row = table.row(("cats", "chase"))
    print(row.counts, row.values(25))
    print([span.extract(run.passages[0].original_text) for span in row.cells[0].spans])
    page = report.discovery.rows(PhraseQuery(kind="shared", n=2, limit=25))
```

| Two-word key | Text 1 | Text 2 | Text 3 |
| --- | ---: | ---: | ---: |
| cats chase | 1 | 1 | 0 |
| chase mice | 1 | 0 | 0 |
| chase birds | 0 | 1 | 1 |
| dogs chase | 0 | 0 | 1 |

There are four distinct keys in the run. Two occur in multiple passages and
none occurs in every passage. The first two passages share one of their three
distinct keys. The first occurrence extracts as “Cats chase” with the capital C.

## Reading results

| Question | Where to look |
| --- | --- |
| Which grammatical categories occurred? | `first.grammar.parts.pos.counts` |
| Which adjective forms and lemmas occurred? | `first.grammar.adjectives.forms` and `.lemmas` |
| How often did the writer use modal verbs? | `first.grammar.groups.modals` |
| How many nouns did each sentence contain? | `first.grammar.sentences.category("NOUN").counts.values` |
| Which predefined phrases occurred? | `report.phrase_rows()` |
| Which sentence patterns occurred? | `report.phrase_rows("patterns")` |
| Which phrases repeat locally? | `report.discovery.rows(PhraseQuery(kind="repeated", passage=0))` |
| Which longer sequences match? | `report.discovery.longest_repeated(0)` and `.longest_shared(0, 1)` |

See the detailed descriptions of [grammar](grammatical-statistics.md),
[fixed expressions](predefined-phrases.md), [sentence patterns](sentence-patterns.md)
and [automatic discovery](automatic-phrase-discovery.md).

### Units and evidence

- Count written words and linguistic tokens separately. A split contraction
  can contribute several tokens at one written position. POS shares use eligible
  tokens. Frequency rates use all written words, including exclusions.
- Use raw counts, per 10 or per 25 with `rate` or row `values`. Preserve precision
  until display. Missing denominators produce `None`. Display this as N/A.
- Grammar tables expose `spans(key)`. Token `word_indices` locate whole words.
  Fixed and pattern cells expose `matches` with `span`, `anchors` and `sections`.
  Automatic cells expose `spans`, `starts` and `word_indices`. Extended matches use
  `match.row.cells`. Highlight each span against its own unchanged source string.
- Character offsets refer to Python code points with exclusive ends. Convert
  offsets for JavaScript UTF-16 before slicing text containing emoji. Preserve
  whitespace, punctuation, casing and original spelling when rendering matches.
  Overlapping highlights may be merged visually. Keep every occurrence in counts.
- Each duplicate keeps its own column. Preprocessing reuses identical sources
  and statistics reuse the same prepared object. Passage coverage counts
  submitted positions. `row.distinct_sources` counts distinct original strings.

### Settings and reuse

`report.metadata` includes the statistics version, MATTR window, discovery
range, phrase and pattern versions, fixed extended limits and preprocessing
versions. Prepared English passages include model, spaCy, linguistic and
punctuation versions. Preserve the snapshot with future saved results.
Older settings alone cannot reproduce a model or catalogue that has changed.

Filters, sorting, display units and pagination read existing results. Adjusting
a calculation setting requires fresh statistics on the prepared data. No new
language model pass is needed for these changes.

## Inputs for Phase 6

- The vocabulary views `wording` and `content` expose `entries`. For each
  passage use `{e.term: e.frequency for e in view.entries}` for the complete
  frequency map. Its keys give the distinct vocabulary.
- For phrase comparisons choose the same length and view in both passages.
  Use `table.indexes[i].positions.keys()` for each complete set. The normalised
  phrase view keeps stop words and one key per written word. The content
  vocabulary can expand a compound or omit a stop word.
- Use `table.shared_count(i, j)` for the intersection. The pair union size is
  the sum of the two distinct counts minus that intersection. `table.union`
  describes the entire run. The displayed page can omit valid keys.
- If either input lacks eligible terms or windows, the corresponding comparison
  is unavailable. Two nonempty sets with no common elements have zero overlap.
  Phase 6 will calculate scores. Phase 5 supplies measurements and evidence.

See [consistency checks](statistics-consistency.md) and the
[benchmark guide](statistics-benchmarks.md) for verification.
