# Text structure and alignment

Phase 3.6A processes a passage whose written words already have original
character spans. Call `preprocess_structure(passage)` once. It reuses
numerical analysis when available and otherwise calls `preprocess_numbers`.
The original passage remains unchanged.

## Paragraphs and sentences

One or more blank lines start a new paragraph. Spaces and tabs on blank
lines are allowed. LF, CRLF and CR are supported. A single line break
does not force a new paragraph or sentence. Outer whitespace is trimmed
from spans, while the original text and internal whitespace are preserved.

Paragraphs and explicit list items force sentence starts. Other starts
come from the English spaCy parser. A sentence needs at least one
written word, including a numerical word. Punctuation-only fragments
remain available as tokens. Boundaries inside written words, references
and recognised numerical expressions are suppressed.

## Lists

At a line start, optional indentation may precede -, * or •, or digits
followed by a full stop or closing parenthesis. A marker requires
horizontal whitespace and content. Each marker records its exact span,
kind and the character position of the first content character.

Markers are excluded from numerical and vocabulary comparisons.
The written word collection stays intact, so a numbered marker extracted
as a written word still contributes to the raw word count. A list item
can contain multiple sentences. Lists do not imply separate paragraphs.

## Alignment

All positions use original Python string offsets with exclusive ends.
Each written word has one alignment with zero-based indices into the
stored non-space tokens, sentences and paragraphs. Token indices may be
empty or shared. Missing sentence or paragraph indices use None.

For example, don't is one written word linked to do and n't.
Sentence lengths use written words. Punctuation tokens remain available
even when no written word overlaps them.

## Limitations

Headings without blank lines, dialogue, ellipses and unusual abbreviations
can depend on the trained model. A line beginning with a number followed
by a full stop and space may resemble a numbered item. Nested list depth,
alphabetical markers and Roman numerals are deferred.

Record the spaCy and model versions with future saved analysis results.
