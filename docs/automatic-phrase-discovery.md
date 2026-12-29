# Automatic phrase discovery

Phase 5C finds consecutive words in the submitted passages. A match describes
wording and cannot establish who wrote a passage. User labels have no effect.
[Predefined phrases](predefined-phrases.md) and [sentence patterns](sentence-patterns.md)
still use their own catalogues and overlap rules. A phrase can appear in both reports.

## Example

```python
from analysis.descriptive import calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.phrase_filters import PhraseQuery
from analysis.run import prepare_run

run = prepare_run(["We like green tea. Green tea helps.", "I drink green tea."])
if run.is_valid:
    report = calculate_run_statistics(run, discovery=DiscoveryConfig(2, 5), check=True)
    d = report.discovery
    row = d.at(2).row(("green", "tea"))
    print(row.counts, row.values(25), row.original_forms)
    for p, cell in zip(run.passages, row.cells, strict=True):
        print([span.extract(p.original_text) for span in cell.spans])
    shared = d.rows(PhraseQuery(kind="shared", condensed=True))
    local = d.rows(PhraseQuery(kind="repeated", passage=0, min_content=1))
    longest = d.longest_shared(0, 1)
```

“Green tea” occurs twice in the first text and once in the second. Its row has
counts `(2, 1)`, coverage 100% and both `repeated` and `universal` set. The
longest extended match is `None` because the shared sequence has only two words.

## Building the indexes

Both [statistics entry points](statistics.md) accept a `discovery` argument.
Statistics version 1.3.0 records this setting in `metadata.discovery`. The
inclusive range defaults to 2–5 written words. Any integer range within 2–10
works, including one length. The MATTR window and input limits are independent.

- `wording` uses the existing wording forms, including case folding and
  typographic apostrophe and hyphen handling. Accents and mathematical case
  follow the [word rules](word-normalisation.md).
- `normalised` also maps known British and American spellings to the common
  key. An ordinary word can use its alphabetic lemma when one aligned noun,
  verb, auxiliary, adjective or adverb token covers the entire word.
  Contractions, compounds, protected and unresolved forms stay intact.
  This is a lexical comparison. It makes no synonym or paraphrase inference.
- Each eligible written word supplies one key, including stop words.
  Sentence, paragraph and list item changes, punctuation between words, numbers,
  URLs, emails and excluded words break the sequence. Whitespace within the
  same segment is allowed. A skipped position never connects its neighbours.
- Every valid starting position counts. “Go go go” has two occurrences of
  “go go” at word positions 0 and 1, plus one three-word sequence.
  The indexes include nested phrases and singletons.

## Reading the results

All passage and word indices are zero-based. Character spans use Python string
offsets with an exclusive end. The original text stays available for highlighting.

| Expression | Result |
| --- | --- |
| `report.passages[i].discovery.at(n, view)` | One passage's index for a length and view |
| `index.positions` | Read-only mapping from word tuples to all start indices |
| `index.cell(key)` | Counts and evidence, with an empty cell for an absent key of the right length |
| `d.at(n, view).masks` | Run-wide union of keys. Bit i indicates presence in passage i |
| `d.at(n, view).row(key)` | One cell per submitted position for a known key |
| `d.at(n, view).shared_count(i, j)` | Count of distinct keys common to two different positions |
| `d.at(n, view).exclusive_repeated[i]` | Distinct repeated keys found only in position i |

The default view is `wording`. Use the complete index keys for set comparisons.
Use `rows` for display. An unknown run key raises `KeyError`.

For each passage and length, `total` is the number N of eligible windows and
`distinct` is the number V of distinct keys. `repeated` counts keys occurring at
least twice. `additional_occurrences` is N − V. `diversity` is 100 V / N and
`repetition_rate` is 100 (N − V) / N. Both percentages are unavailable for N = 0.
`highest_frequency` is zero on empty input. `most_frequent` includes all ties.

Each cell retains `starts` and exposes `word_indices`, `spans`, distinct
`original_forms` in encounter order, `sentence_indices`, percentage
`sentence_coverage`, sentence `openings` and per-occurrence `content_counts`.
A compound with multiple content terms counts as one content-bearing written
word. Rates use **all written words in that passage** as the denominator.
`cell.rate()` and `row.values()` accept `"raw"`, 10 or 25. A rate with no
written words is unavailable. Raw counts remain integers.

Run summaries give `union`, `shared`, `partial`, `universal`, per-position
`exclusive` and `exclusive_repeated` counts. Each row reports `counts`, `total`,
`passage_indices`, `passage_count`, percentage `coverage` and `distinct_sources`.
Identical submissions occupy separate columns and share their computed indexes
when preprocessing reused the passage. Distinct sources count exact original
strings containing the phrase, including differences in case or spacing.

## Display filters

`d.rows(PhraseQuery(...))` reads stored indexes. Defaults show the first 25
shared keys in the wording view. Set `offset` and `limit` for another page.

| Kind | Condition |
| --- | --- |
| `all` | Any indexed key |
| `repeated` | At least twice in a single passage |
| `shared` | Present in at least two submitted positions |
| `universal` | Shared across every position |
| `partial` | Shared across a proper subset |
| `exclusive` | Present in just one position |
| `exclusive_repeated` | Exclusive and repeated |
| `singleton` | Exactly one occurrence in the whole run |

- Choose `view`, optional exact length `n` and optional focus `passage`.
  `min_count` applies to one qualifying passage, `min_total` to the sum and
  `min_passages` to the number of positions containing the key. Focusing a
  passage keeps the complete row and requires a local match there.
- `min_content=1` or `2` requires that many content-bearing written words.
  `content_edges=True` requires both endpoints to carry content. One occurrence
  in a qualifying passage must meet both tests. All original counts remain
  visible even when the same wording has different grammatical uses.
- `condensed=True` considers selected lengths from longest to shortest before
  sorting or pagination. Hide a key only when every occurrence in every passage
  is covered by retained longer keys with at least two combined occurrences.
  One independent occurrence keeps the shorter key visible. Extended matches
  have their own report and never hide indexed phrases.
- Default shared ordering uses passage count, length, combined count and
  alphabetical key. Repetition defaults to highest local count, length and
  alphabetical key. Explicit orders are `frequency`, `relative`, `combined`,
  `coverage`, `longest` and `alphabetical`. Local frequency and relative rate
  use the highest value across passages unless a focus is supplied.

## Longer wording matches

`d.extended` contains maximal exact wording matches of 6–50 words, independently
of the configured window lengths. The search groups identical six-word starts,
extends promising groups and compares their neighbouring words. It avoids
building all pairs of occurrence positions. Only a pair that cannot extend
left or right inside its segments qualifies, except at the 50-word bound.

Each match contains a full `row` of occurrences and the qualifying passage
`pairs`. A pair `(i, i)` represents two different starts in one passage. A
third passage can contain the wording while sharing a longer sequence with
one of the others. The pair list records where this length is maximal.
`capped_pairs` identifies pairs with a matching continuation beyond 50 words.
For those pairs report “at least 50”. An exact 50-word match can be uncapped.

`longest_repeated(i)` and `longest_shared(i, j)` return the longest qualifying
extended match, breaking ties alphabetically, or `None`. For a standalone
passage result `s`, use `compare_discoveries((s.discovery,))` from
`analysis.phrase_discovery` to search for longer local repetitions.

## Verification

`check=True` rebuilds the indexes from existing annotations and checks the
comparison and extended evidence. It does extra work without reloading the model.
Run `python -m unittest discover -s tests` for automated tests, including small
exhaustive comparisons, source offsets, content filters and the English pipeline.
