# Phase 3.6C · Punctuation and symbols

Call `prepare_passage(text)` to run the complete pipeline. For an existing
Phase 3.6B passage, call `classify_punctuation(passage)` from
`analysis.punctuation`. It returns a new passage and does not invoke spaCy.
Retain `punctuation_version` with the linguistic and model versions when
saving a run. Punctuation does not change vocabulary or sentence boundaries.

## Source positions

Each Unicode punctuation or symbol character gets one PunctuationMark in
source order, including symbols such as currency signs and emoji. Modifier
apostrophes are also included. Python string offsets are zero-based, with
the end excluded. Use `mark.span.extract(passage.original_text)` for the
original glyph. A multi-character emoji can contain several code points.

The category describes the mark, and the role describes its use. Reuse
reference, numerical, list, technical and word evidence before inspecting
remaining runs, quotes, brackets and prose. Keep only one primary role.
Sentence-terminal status is independent. For example, the last dot of
U.S. can be an abbreviation mark and also end a sentence.

For each existing sentence, look behind whitespace and closing quotes or
brackets. Flag only the last eligible terminal character, including the
last mark of a mixed run. No inferred full stop is added to a heading.

## Counting

Use `punctuation_counts(passage, view)` to return a fresh Counter.

| View | Keys | Counting unit |
| --- | --- | --- |
| raw | Original glyphs | One per character |
| prose (default) | Categories | Individual prose marks with grouped ellipses and dash runs |
| specialised | Contextual roles | One per non-prose character, including unresolved marks |

For `Dr. Smith paid $1,250.50. However, he wasn't satisfied.` there are
four raw full stops and two raw commas. Prose contains two full stops and
one comma. The abbreviation, currency sign, numeric separators and
contraction apostrophe remain available in the specialised view.
Raw and prose totals can differ because they use different units.
Rates per 10 or 25 written words belong to the later statistics phase.

## Sequences and delimiters

- Inspect `punctuation_sequences` for span, kind, length and optional spacing.
  Both ... and … count once as an ellipsis. Longer runs are extended ellipses.
  A run such as ?! gives one mixed sequence and two individual prose marks.
  Adjacent runs of different families remain separate.
- A prose dash records whitespace on both sides, before only, after only
  or neither. A double hyphen uses the spacing around the entire run.
  A line-start bullet, compound, numeral or identifier retains its own role.
- Inspect `punctuation_pairs` for opening and closing spans, kind, matched
  status and one-based depth. Use matched records for pair counts. A missing
  endpoint is None. A mismatched closer never crosses another open pair.
  Quotes and brackets share a nesting stack. Technical and list delimiters
  do not enter that stack.

## Limits

The classifier relies on upstream word, number and sentence decisions.
Ambiguous apostrophes, measurement-like quotes, abbreviations and arithmetic
use conservative English heuristics. Unresolved punctuation remains visible.
Citation styles, programming language syntax, Markdown and full mathematical
parsing are outside this phase. Line wrapping and inconsistent quotation
styles may affect pairing. Counts describe usage and do not establish authorship.
