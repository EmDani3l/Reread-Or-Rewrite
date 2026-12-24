# Reread or Rewrite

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
- Retain grammatical tags and lemmas for later analysis. Initially compare the word forms defined below without stemming or automatic synonym matching.

### 2. How the two views differ

The distinction between the views is agreed. The exact handling of ambiguous forms, negation and numerical expressions below is a proposed starting point for tests.

| Input | Written statistics and wording overlap | Content-word overlap |
| --- | --- | --- |
| `don't` and `do not` | One word versus two. Count one contraction in the first form. | Expand `don't` to `do not` before filtering either form. |
| `AI-generated` and `AI generated` | One word versus two. Retain the hyphen in the first form. | Both yield `ai` and `generated`. |
| `well-known` and `well known` | Preserve the different written forms. | Both yield `well` and `known` before stop-word filtering. |
| `re-sign` and `resign` | Different forms. | Split the hyphen into a word boundary. Never join the letters into `resign`. |
| `John's book` | Preserve the possessive. | Do not automatically expand possessive `'s` to `is`. |
| `the`, `and`, `of` | Include in counts and similarity. | Exclude using the selected English stop-word list. |
| `not`, `no`, `never` | Retain. | Retain as exceptions to help distinguish affirmative and negative statements. |
| `43`, `forty-three`, `forty three` | Count written words normally. Record each example as one number expression and exclude it from wording similarity. | Exclude the complete recognised expression before filtering stop words. |

**Contraction rules.** Start with a small list of unambiguous forms. Preserve uncertain forms such as `he'd` when the context does not identify `he had` or `he would`. Keep each expanded term linked to the source contraction.

**Stop-word rules.** Use the same versioned English stop-word list for both passages. Expand contractions before filtering so `don't` and `do not` are treated consistently. Keep the excluded words available for frequency tables.

### 3. Number formatting

Report how numbers are expressed as a separate writing habit. Recognise the whole expression before splitting hyphenated compounds. For the initial version, focus on unambiguous digit forms and English cardinal numbers. Keep mixed identifiers such as `COVID-19` intact.

| Original text | Written words | Digit expressions | Spelled-out expressions |
| --- | ---: | ---: | ---: |
| We reviewed 43 reports. | 4 | 1 | 0 |
| We reviewed forty-three reports. | 4 | 0 | 1 |
| We reviewed forty three reports. | 5 | 0 | 1 |

Show the counts and the proportion written in digits. Divide the number of digit expressions by all recognised digit and spelled-out expressions. If none occur, display **N/A**. A spelling difference such as `43` versus `forty-three` should not change either vocabulary score.

Because both scores exclude number values, `43 reports` and `50 reports` can also have identical vocabulary scores. Indicate that numbers were excluded and let users inspect the originals. An identical score does not imply factual agreement.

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

Assume that the stop-word list removes `we` and `do` and the negation exception keeps `not`.

| Measurement | A | B |
| --- | --- | --- |
| Written words | 5 | 7 |
| Contractions | 1 | 0 |
| Hyphenated compounds | 1 | 0 |
| Wording terms | we, don't, publish, ai-generated, reports | we, do, not, publish, ai, generated, reports |
| Content terms | not, publish, ai, generated, reports | not, publish, ai, generated, reports |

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

Before implementation, confirm the first contraction list, number range, treatment of ambiguous uses of `one`, and the stop-word exceptions. Record these decisions with the analysis version.