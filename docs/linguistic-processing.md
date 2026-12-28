# Phase 3.6B · Linguistic classification and comparison terms

Use `prepare_passage(text)` from `analysis.preprocessing` for one passage.
Run validation separately. For an existing passage with extracted words, use
`preprocess_linguistics(passage)`. For an aligned Phase 3.6A result,
`build_comparison_terms(passage)` in `analysis.comparison_terms` needs no model.
All three return a new ProcessedPassage. Existing structure-only calls are unchanged.

## How to interpret the two views

- Wording keeps normalised written forms, including stop words, possessives,
  inflections, spelling choices, contractions and compounds.
- Content compares eligible vocabulary. Use the same language model and
  linguistic policy for every passage in a run. Scores do not prove shared
  meaning or authorship. Labels never enter the pipeline.
- A word with wording set to None stays excluded. Numbers, list markers and
  references keep their original offsets. Do not join phrases across these gaps.
- One written word may have zero or several content terms. Use words for
  sentence lengths and rates, tokens for grammatical counts and word spans
  for highlighting. Use the original alignments to see all POS and tag values.
- Word kinds follow written-word order. The version in linguistic_version
  identifies the project rules. Save it alongside spacy_version and model_version.
  Increment the policy version when the rules change.

## Classification order

1. Honour existing exclusions. Protect mixed alphanumeric identifiers, hashtags,
   dotted initials, C++, C# and the mathematical forms recognised by extraction.
2. Expand listed contractions to comparison components. Negative auxiliaries
   include not. The spelling cannot expands without counting a contraction.
3. Use the aligned possessive tag or a supported trailing plural apostrophe to
   remove a possessive ending. Resolve ambiguous 's and 'd with auxiliary
   evidence. An unresolved pronoun contraction counts as a contraction and
   retains its normalised form. Other uncertain forms are preserved.
4. Split eligible hyphens using the original offsets. Match each component
   only to an exact token span. A token covering several components cannot
   supply the lemma for every component.
5. Use lemmas for common nouns, verbs, auxiliaries, adjectives and adverbs.
   Preserve proper names. Fall back to the written form if evidence is missing.
   Apply the project spelling map to eligible terms after lemmatisation.
6. Filter using the fixed English policy in analysis/stopwords.py. The list
   is a curated subset of common English stop words, independent of runtime
   spaCy changes. Keep negations and lexical uses tagged NOUN, PROPN, VERB
   or ADJ. For example, keep will as a noun and filter will as an auxiliary.

## Limitations

Model predictions can vary across contexts. A compound and its spaced form may
receive different lemmas. Multiple contractions, ambiguous names, acronyms
and nested compounds with apostrophes may retain the whole written form.
Unknown words keep the normalised spelling unless filtered by the stop list.
No synonym matching, stemming or word-sense disambiguation is applied.
