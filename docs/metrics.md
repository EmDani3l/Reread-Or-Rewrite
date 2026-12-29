# Reread or Rewrite

## Phase 5D · Measurement reference

Start with the [statistics interface](statistics.md). The original preprocessing
rules below describe the two vocabulary views. Phrase normalisation preserves
one position per eligible written word and keeps stop words.

| Measurement | Population or unit | Reference |
| --- | --- | --- |
| Part-of-speech share | Eligible linguistic tokens | [Grammar](grammatical-statistics.md) |
| Counts per 10 or 25 | All written words, including excluded words | [Statistics](statistics.md) |
| Fixed phrase or pattern | Accepted matches of a catalogue family | [Phrases](predefined-phrases.md) and [patterns](sentence-patterns.md) |
| Phrase diversity | Distinct keys divided by eligible windows of the same length, in percent | [Discovery](automatic-phrase-discovery.md) |
| Repetition rate | Additional occurrences divided by eligible windows, in percent | [Discovery](automatic-phrase-discovery.md) |
| Passage coverage | Positions containing the key divided by submitted positions, in percent | [Linguistic statistics](linguistic-statistics.md) |
| Sentence coverage | Distinct matched sentences divided by recognised sentences, in percent | [Linguistic statistics](linguistic-statistics.md) |

An empty denominator gives an unavailable rate. A valid population with zero
matches gives zero. Report independent phrase lengths and views separately.
See [diagnostics](statistics-consistency.md) and [benchmarking](statistics-benchmarks.md).

## Phase 3.1 · Text preprocessing and comparison rules

Keep the original passage intact. Derive two views of its words so users can ask different questions about the same pair of passages.

| View | Question | Terms used |
| --- | --- | --- |
| **Wording overlap** | How similar are the words and forms the writers actually used? | All eligible written words, including stop words. Keep contractions and hyphenated compounds intact. |
| **Content-word overlap** | How much vocabulary do the passages share once common grammatical words and selected spelling differences are set aside? | Expand unambiguous contractions, split internal compound hyphens and filter stop words. |

Neither score measures meaning directly. Wording overlap also reflects the subject matter. Show separate style measurements such as contraction use, punctuation and sentence length alongside the scores. User-supplied categories, names and notes never influence the analysis.

### 1. Shared preprocessing

- Preserve original characters, capitalisation, punctuation, spaces and line breaks. Keep start and end positions for each match in the source, using an inclusive start and exclusive end.
- Count written words separately from spaCy’s linguistic tokens. A contraction, possessive or hyphenated compound can count as one written word even when the language model splits it.
- Use lowercase forms for both comparison views. Match straight and curly apostrophes consistently. Preserve the original forms for display and highlighting.
- Use sentence boundaries from the English spaCy pipeline. Treat one or more blank lines as a paragraph break. Repeated spaces and single line breaks do not add words.
- Count punctuation in context. For example, the comma in `1,200` is a numeric separator, and the apostrophe in `don’t` is part of a contraction. Record them separately from sentence punctuation and quotation marks.
- Use eligible lemmas in the content view and written forms in the wording view. See [Phase 3.6B](linguistic-processing.md) for classification, exclusions and the versioned stop-word policy.

### 2. How the two views differ

The distinction between the views is agreed. The exact handling of ambiguous forms, negation and numerical expressions below is a proposed starting point for tests.

| Input | Written statistics and wording overlap | Content-word overlap |
| --- | --- | --- |
| `don't` and `do not` | One word versus two. Count one contraction in the first form. | Expand `don't` to `do not` before filtering either form. |
| `AI-generated` and `AI generated` | One word versus two. Retain the hyphen in the first form. | Both yield `ai` and the eligible form of `generated` when tagged consistently. |
| `well-known` and `well known` | Preserve the different written forms. | Both yield `well` and `known` before stop-word filtering. |
| `re-sign` and `resign` | Different forms. | Split the hyphen into a word boundary. Never join the letters into `resign`. |
| `John's book` | Preserve the possessive. | Do not automatically expand possessive `'s` to `is`. |
| `the`, `and`, `of` | Include in counts and similarity. | Exclude using the selected English stop-word list. |
| `not`, `no`, `never` | Retain. | Retain as exceptions to help distinguish affirmative and negative statements. |
| `43`, `forty-three`, `forty three` | Count written words normally. Record each example as one number expression and exclude it from wording similarity. | Exclude the complete recognised expression before filtering stop words. |

**Contraction rules.** Start with a small list of unambiguous forms. Preserve uncertain forms such as `he'd` when the context does not identify `he had` or `he would`. Keep each expanded term linked to the source contraction.

**Stop-word rules.** Use the same versioned English stop-word list for both passages. Expand contractions before filtering so `don't` and `do not` are treated consistently. Keep the excluded words available for frequency tables.

### 3. Number formatting

Numerical formatting is measured as a separate writing habit.

Recognised numerical content is excluded from wording and content-word
similarity calculations. The original written words and character
positions remain available for counting and highlighting.

The complete preprocessing rules are documented in
[number-recognition.md](number-recognition.md).

#### 3.1 Numerical expression counts

Each complete recognised numerical expression counts once.

| Original text | Written words | Digit expressions | Spelled-out expressions |
| --- | ---: | ---: | ---: |
| We reviewed 43 reports. | 4 | 1 | 0 |
| We reviewed forty-three reports. | 4 | 0 | 1 |
| We reviewed forty three reports. | 5 | 0 | 1 |

Mixed numerical expressions count once regardless of the number of
internal components.

Numerical ranges count once regardless of the number of endpoints.

The detailed numerical analysis retains endpoint and component
information for secondary measurements.

#### 3.2 Pure digit preference

This measurement compares numbers expressed entirely using digits
with numbers expressed entirely using English cardinal words.

Let:

- D represent independent digit expressions.
- S represent independent spelled-out expressions.
- M represent independent mixed numerical expressions.

$$
\text{Digit preference} = \frac{D}{D+S}\times100
$$

Mixed numbers, special formats, ranges and ambiguous expressions are
excluded from this calculation.

When the denominator is zero, display **N/A**.

#### 3.3 Overall numerical form distribution

Calculate the proportion of eligible independent numerical expressions
belonging to each writing form.

$$
\text{Digit share} = \frac{D}{D+S+M}\times100
$$

$$
\text{Spelled-out share} = \frac{S}{D+S+M}\times100
$$

$$
\text{Mixed share} = \frac{M}{D+S+M}\times100
$$

Dates, times, fractions, ratios, ranges and ambiguous expressions are
excluded from these three proportions.

When the denominator is zero, display **N/A**.

#### 3.4 Worked example

| Expression | Classification |
| --- | --- |
| `43` | Digits |
| `15` | Digits |
| `twenty` | Spelled-out |
| `three hundred` | Spelled-out |
| `2 million` | Mixed |
| `5 billion` | Mixed |
| `$3.5 million` | Mixed |
| `12/05/2025` | Date |
| `10:30 AM` | Time |
| `3–5 million` | Mixed range |

| Measurement | Result |
| --- | ---: |
| Total numerical expressions | 10 |
| Digit expressions | 2 |
| Spelled-out expressions | 2 |
| Mixed expressions | 3 |
| Special formats and ranges | 3 |
| Pure digit preference | 50.00% |
| Digit share | 28.57% |
| Spelled-out share | 28.57% |
| Mixed share | 42.86% |

#### 3.5 Ambiguous expressions

Ambiguous expressions contribute to the total recognised numerical
expression count and a separate ambiguity count.

Exclude them from measurements that require confident numerical
interpretation.

Overlapping component expressions must not be counted independently.

#### 3.6 Range and component measurements

Potential secondary formatting measurements include:

- Range connector preferences.
- Repeated and inherited scales.
- Repeated and inherited currencies.
- Digit and spelled-out coefficient usage.
- Numerical form changes within mixed expressions.
- Hyphenated numerical word usage.
- Decimal usage.
- Percentage usage.
- Thousands separator usage.

The numerical preprocessing system retains the information required
for supported measurements. Metric calculations are planned for
Phase 4.

#### 3.7 Vocabulary and punctuation interactions

A spelling difference such as `43` versus `forty-three` should not
change either vocabulary score.

Because numerical values are excluded, `43 reports` and `50 reports`
can also have identical vocabulary scores.

Indicate when numerical content has been excluded and allow users to
inspect the original passages.

An identical vocabulary score does not imply factual agreement.

Excluded numbers break consecutive phrase sequences.

External range prefixes and connectors remain eligible for wording
analysis. Internal numerical connectors are excluded with their
numerical components.

Numerical decimal points, grouping separators and range connectors
should be distinguished from ordinary grammatical punctuation.

Always use the original written word count for relative frequency
calculations per 10 or 25 words.

### 4. Scores and display

For each distinct passage pair, report both views for the following two measures.

| Measure | Calculation | Interpretation |
| --- | --- | --- |
| Vocabulary overlap | Divide the count of shared distinct terms by the count of distinct terms in either passage. | Jaccard similarity shows how much vocabulary is shared. |
| Word frequency similarity | Align the count vectors by term and calculate their cosine similarity. | Higher values indicate more similar patterns of word use. |

Display each measure as a percentage. If either passage has no eligible terms in a view, show **N/A** with a reason. Use **0%** when both have eligible terms and none overlap. Always use the original written word count for rates per 10 or 25 words.

For the first version, calculate exact phrase overlap from consecutive written words within a sentence. Keep stop words in phrases. An excluded number breaks a sequence so that removing it cannot create a phrase that never appeared.

### 5. Worked example

**A** — We don’t publish AI-generated reports.

**B** — We do not publish AI generated reports.

Assume that the stop-word list removes `we` and `do` and the negation exception keeps `not`. Assume `generated` is tagged as a verb with lemma `generate` in both passages.

| Measurement | A | B |
| --- | --- | --- |
| Written words | 5 | 7 |
| Contractions | 1 | 0 |
| Hyphenated compounds | 1 | 0 |
| Wording terms | we, don't, publish, ai-generated, reports | we, do, not, publish, ai, generated, reports |
| Content terms | not, publish, ai, generate, report | not, publish, ai, generate, report |

The wording sets share three of nine distinct terms, giving **33.3%** vocabulary overlap. The content sets share five of five, giving **100%**. The original word counts stay at five and seven.

### 6. Checks for implementation

- [ ] Switching views preserves word counts, punctuation and highlights.
- [ ] Straight and curly apostrophes produce equivalent comparison terms.
- [ ] Contractions expand only in the content view. Possessives remain distinguishable.
- [ ] Hyphenated and spaced compounds match in the content view without joining unrelated words.
- [ ] The three number examples give equal vocabulary scores and different formatting counts.
- [ ] A passage containing only stop words can still have a wording score when its content score is unavailable.
- [ ] A passage containing only numbers has number-format statistics and no eligible vocabulary score.
- [ ] Every pair uses the same rules, regardless of passage order or user labels.

Numerical recognition and exclusion conventions are documented in
[number-recognition.md](number-recognition.md).

Confirm the contraction list, linguistic preprocessing rules and
stop-word exceptions during the remaining preprocessing phases.

Record changes to recognition rules, metric definitions and linguistic
models with the analysis version.