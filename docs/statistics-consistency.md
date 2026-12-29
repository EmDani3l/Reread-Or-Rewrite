# Checking statistics

Use `check=True` during development. Preprocessing checks and statistics checks
are separate. The normal path leaves both disabled. For an existing run use
`check_run_statistics(run, report)` from `analysis.statistics_consistency`.
For one prepared passage and its result use `check_passage_statistics(p, s)`.
Successful checks return normally. A discrepancy raises
`StatisticsConsistencyError`. Passage errors identify the one-based input
position. Keep chained exceptions internal.

## What the checks establish

| Area | Requirements |
| --- | --- |
| Version and settings | Results agree with current calculation settings, catalogue versions and prepared inputs |
| Structure and vocabulary | Original lengths, term positions, ranks, frequencies, diversity and MATTR agree |
| Evidence | Table totals, ordering, word denominators and original span bounds agree |
| Grammar | Eligible and excluded tokens account for every token. POS shares total 100% for a nonempty population |
| Grammatical highlights | Token indices and spans match preprocessing. Linked words overlap the token |
| Fixed and structural matches | Ordered word ranges, sentence and paragraph bounds, anchors, sections and catalogue counts agree |
| Automatic discovery | Each legal start appears once per length and view. Keys, source words and segment boundaries agree |
| Comparison | Submitted order, exact duplicate reuse, memberships, full intersections and coverage agree |
| Extended matching | Positions, wording, pair-specific maximality and continuation beyond the cap agree |

For a segment of L consecutive eligible words and phrase length n, the number
of windows is max(0, L − n + 1). Sum over segments. A six-word segment yields
5, 4, 3 and 2 windows of lengths 2, 3, 4 and 5. Splitting it into two three-word
segments gives 4, 2, 0 and 0. Both views preserve these window counts.

Each distinct key contributes its frequency minus one additional occurrences.
Diversity and repetition percentages sum to 100 for nonempty indexes. Both
are unavailable for empty indexes. Shared keys split into universal and
partially shared keys. Adding per-passage exclusive counts to the shared count
gives the union. Each pairwise intersection equals the common distinct keys
of the two complete indexes, including keys outside the current display page.

For longer wording matches the checker examines surrounding words to verify
that a qualifying pair cannot extend in either direction. At 50 words, a pair
that can continue to the right is marked as capped. Segment boundaries prevent
extension. The checker also reruns the extended search to detect missing groups.
Catalogue checks reuse the matchers. Hand-counted regressions and independent
window and set calculations provide additional coverage.

## Regression tests

Run `python -m unittest discover -s tests` in the project virtual environment.
Hand-labelled tests isolate counting rules. Corruption tests alter one result
field at a time. Relationship tests permute inputs, duplicate passages, apply
display filters and change calculation settings. The pipeline tests use the
installed English model and numerical recognisers. These checks verify internal
agreement and selected examples. They cannot guarantee that a model interpreted
every ambiguous word correctly.

[Return to statistics](statistics.md) · [Benchmarking](statistics-benchmarks.md)
