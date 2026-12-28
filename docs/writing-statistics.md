# Writing statistics (Phase 4C)

Use the same entry points as [descriptive statistics](descriptive-statistics.md)
and [vocabulary statistics](vocabulary-statistics.md). Each processed passage
has five additional result groups. Calculating them uses existing annotations
and the original text. It does not invoke spaCy or rerun numerical recognition.
The run API retains the original order and reuses results for shared passages.

```python
from analysis.descriptive import calculate_passage_statistics
from analysis.preprocessing import prepare_passage

p = prepare_passage("We don't agree, do we? Colour or color?")
s = calculate_passage_statistics(p)
commas_per_25 = s.punctuation.prose.rate("comma", 25)
question_share = s.punctuation.sentence_endings.share("question")
forms = [span.extract(p.original_text)
         for span in s.writing_habits.contractions.spans("don't")]
```

## Frequencies, evidence and denominators

An immutable `OccurrenceTable` stores `rows` of labels and original spans.
The most frequent labels appear first, with alphabetical tie breaks.
Occurrences within a label follow source order. Offsets are zero-based and
exclude the end position. `counts` gives the ranked label/count pairs.
`count(key)` and `spans(key)` return zero and an empty tuple for an absent label.

| Operation | Meaning |
| --- | --- |
| `t.total` | Sum of all label counts in this table |
| `t.rate("comma")` | Raw count |
| `t.rate("comma", 10)` | Count × 10 / written words |
| `t.rate(unit=25)` | All hits × 25 / written words |
| `t.share("comma")` | 100 × comma count / table hits |
| `t.share(key, denominator=n)` | 100 × label count / specified population |

Use the full written word count for rates, including excluded words. Use table
shares for mutually exclusive categories. The habits, whitespace and numerical
attribute tables can contain several observations for one source occurrence.
For these, choose the relevant population explicitly. For instance,
`s.numerical.attributes.share("currency", denominator=s.numerical.expression_count)`
measures expressions with currency symbols. A missing denominator population
gives `None`. Zero hits in a nonempty population give 0. Round only for display.

## Writing habits and formatting

- `writing_habits.counts` includes `contraction`, its two subsets
  `confirmed_contraction` and `ambiguous_contraction`, plus `possessive`,
  `compound`, `unresolved`, `technical`, `dotted_initialism`, `url` and `email`.
  An address counts once. Dotted initials have their own category, separate
  from other protected technical expressions.
- `contractions` and `compounds` rank wording forms. Straight and typographic
  apostrophes share a key. Spans preserve their original spelling and case.
  Numerically excluded forms such as a recognised `forty-three` stay out of
  the compound table.
- `formatting.case` considers only cased letters in eligible words. The labels
  are `uppercase`, `lowercase`, `initial_capital` and `mixed_case`. A lone
  capital counts as uppercase. Protected forms and excluded words are omitted.
- `formatting.list_items` uses the original `numbered` and `bullet` markers.
  `formatting.whitespace` records each run of two or more ordinary spaces,
  each tab and each physical line break. CRLF counts once. A blank line is
  a whitespace-only or empty line terminated by a line break. A final newline
  does not add an extra empty line.

## Numerical formatting

`numerical.categories` counts each accepted expression once. Categories are
`digits`, `spelled_out`, `mixed`, `date`, `time`, `fraction`, `ratio`,
`ambiguous`, `range` and `mixed_range`. Unknown categories remain visible
as `unclassified`. `numerical_word_indices` lists the distinct written words
overlapping the numerical exclusion spans, preserving their original indices.

`representations` includes independent digit, spelled-out and mixed numbers.
A passage with 43, forty-three and a date has two independent numbers and
three expressions. The digit share is 50%. Both endpoints of a range belong
to that range alone. With only ranges, the digit share is unavailable.

- `attributes` records digit integers, decimal notation, explicit signs,
  thousands separators, percentages, hyphenated or spaced spellings, and
  the word “and” in independent numbers. A mixed decimal retains its decimal
  flag. Hyphenated spelling takes priority when a spelling also contains spaces.
- `currency` in the attribute table counts expressions containing a currency
  symbol, including ranges. `currency_symbols` counts individual glyphs.
- `date_styles` distinguishes written English months and numeric dates.
  `clock_styles` records `am_pm`, `24_hour` or `unspecified`. Only zero hours
  or hours above 12 demonstrate 24-hour usage without a meridiem marker.
- `range_styles` distinguishes dash and written connections. `connectors`
  gives the exact dash or lowercased connector word. Prefer the gap between
  existing endpoints. An uncertain connector leaves the style unclassified.

## Spelling

`spelling.british` and `spelling.american` use the existing exact spelling
map before content normalisation. Each has frequency and evidence tables.
`distinct_british` and `distinct_american` count different observed forms.
`mixed_pairs` lists pairs where both variants occur. Percentages and
`dominant_share` use only recognised occurrences. A tie gives 50%.
With no recognised forms these three percentages are unavailable. These
figures describe spellings in the passage, without inferring authorship.

## Punctuation

The `prose`, `raw` and `specialised` tables follow the existing
[punctuation rules](punctuation.md). Use prose by default. A grouped ellipsis
or dash run counts once in prose. The combination `?!` has two prose marks,
one sequence and at most one sentence ending.

- `dashes.types` and `dashes.spacing` count each prose dash or grouped dash
  once. Spacing is `both`, `before`, `after` or `neither`.
- `pairs.quotes`, `quote_styles` and `brackets` count complete pairs.
  `unmatched` keeps single endpoints. `nested` and the maximum depths use
  matched pairs within each family independently. Depth starts at one and is
  zero for an absent family. `parenthetical_word_counts` includes empty
  parentheses and counts nested parentheses separately in opening order.
- `sequences.kinds` and `sequences.exact` record kinds and original strings.
  `lengths` summarises character counts, including the mean and maximum.
  One Unicode ellipsis has length one. Three full stops have length three.
- `sentence_endings` gives one observation per recognised sentence. A marked
  terminal before a closing quote or bracket counts. Repeated questions,
  repeated exclamations, mixed endings and ellipses retain their own labels.
  The `none` label stores the whole sentence span when no terminal was marked.

Run `python -m unittest discover -s tests` from the repository root.
The full pipeline tests require the existing English model and numerical modules.
