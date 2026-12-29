# Predefined phrases

Phase 5B adds `phrases` to every [passage result](statistics.md). Each passage
has independent `fixed` and `patterns` summaries. User labels have no effect.
An occurrence describes wording, regardless of authorship. Phase 5C also
[discovers repeated and shared sequences](automatic-phrase-discovery.md).

## Comparing passages

```python
from analysis.descriptive import calculate_run_statistics
from analysis.run import prepare_run

run = prepare_run(["In addition to this, I think we agree.", "I think we agree."])
if run.is_valid:
    report = calculate_run_statistics(run, check=True)
    for row in report.phrase_rows("fixed"):
        print(row.label, row.values(), row.values(25))
        for passage, cell in zip(run.passages, row.cells, strict=True):
            print([m.span.extract(passage.original_text) for m in cell.matches])
```

`phrase_rows("fixed")` returns one row per phrase found anywhere in the run.
Use `"patterns"` for [structural matches](sentence-patterns.md). Ordering follows
the catalogue. Every input has a cell in its original position even if two texts
are identical. Absent matches have count zero. Set `include_unused=True` to show
all rules. A row for “in addition to” in the example has counts (1, 0).
The “in addition” prefix contributes no separate hit.

## Summary fields

Start from `s.phrases.fixed` or `s.phrases.patterns` for a single passage.

| Field | Meaning |
| --- | --- |
| `total`, `distinct` | Accepted occurrences and number of observed families |
| `matches` | Ordered evidence records, including repetitions |
| `counts` | Ranked occurrence table keyed by rule ID |
| `categories` | Ranked totals for functional categories |
| `openings` | Rule occurrences at sentence openings |
| `most_frequent`, `top_category` | Highest-frequency ID or category. Ties use alphabetical key order. Empty summaries give None. |
| `covered_sentences` | Sorted, unique zero-based sentence positions |
| `sentence_coverage` | 100 × covered sentences / recognised sentences |
| `entry(key)` | One family, including unused rules. An unknown key raises KeyError. |

Each entry has `key`, `category`, `label`, `matches`, `count`, `opening_count`,
`variants`, `distinct_variants` and `sentence_coverage`. Use `entry.rate()` for
raw counts, `entry.rate(10)` or `entry.rate(25)` for counts scaled by the original
written word total. Category and opening tables support the same units via
`.rate(key, unit)`. No rerun is required. A zero denominator gives `None`.
Sentence coverage counts each covered sentence once, including both sentences
of an accepted two-sentence pattern. Category counts describe the registered
wording. They do not determine a writer's intentions.

## Matching and highlighting

The cached prefix tree consumes the Phase 3 wording forms in source order.
Case, typographic apostrophes and ordinary whitespace variants are normalised.
Stop words remain. A hyphenated written word stays intact. Contracted, expanded
and regional spellings share a family only when listed together. No stemming,
synonym expansion or unrestricted lemmatisation is applied.

A match needs consecutive eligible written words separated by whitespace.
Ordinary line wrapping is allowed within a sentence. Punctuation outside a
phrase is harmless. Punctuation between its words, a sentence or paragraph
boundary, list item change, number, URL or email breaks the sequence.
Exclusions stay in place. Removing a number cannot turn “as a 43 result” into
“as a result”.

Choose the earliest start and the longest complete phrase at that start, then
resume after it. Repetitions stay separate. Fixed and flexible results may overlap.
A fixed match has one anchor, no variable sections and a full source span.
Use `m.span.extract(p.original_text)` for the exact spelling. `m.word_indices`,
`m.sentence_indices` and `m.paragraph_index` point to the original passage.
A surrounding example can use the first and last referenced sentence boundaries.
Offsets count Python characters from zero and exclude the end position.

## Editing the catalogue

Edit `_GROUPS` in `analysis/phrase_definitions.py`. Each string is one family.
Append wording variants using a vertical bar. Keep the first spelling stable
because it determines the key. Every variant must be at least two written words.
Compilation rejects ambiguous duplicate keys or normalised variants. Update
`PHRASE_VERSION` for catalogue changes. Structural rules have their own version.
Changing a published matching policy also requires a statistics version review.

Run `python -m unittest discover -s tests` after editing. Each listed spelling
is automatically exercised by the definition tests. The optional `check=True`
diagnostics verify match positions, variants, counts, coverage and boundaries
from the prepared source without invoking the language model.

## Catalogue

Version 1.0.0 includes 131 families and 147 variants.

### Addition

| Rule ID | Registered wordings |
| --- | --- |
| `in_addition` | in addition |
| `in_addition_to` | in addition to |
| `as_well_as` | as well as |
| `on_top_of_that` | on top of that |
| `what_is_more` | what is more, what's more |
| `another_important_aspect` | another important aspect |
| `building_on_this` | building on this |
| `along_with` | along with |
| `coupled_with` | coupled with |

### Contrast

| Rule ID | Registered wordings |
| --- | --- |
| `on_the_other_hand` | on the other hand |
| `in_contrast` | in contrast |
| `by_contrast` | by contrast |
| `rather_than` | rather than |
| `instead_of` | instead of |
| `as_opposed_to` | as opposed to |
| `even_though` | even though |
| `despite_the_fact_that` | despite the fact that |
| `in_spite_of` | in spite of |
| `that_being_said` | that being said |
| `having_said_that` | having said that |
| `at_the_same_time` | at the same time |

### Consequence

| Rule ID | Registered wordings |
| --- | --- |
| `as_a_result` | as a result |
| `as_a_consequence` | as a consequence |
| `due_to` | due to |
| `due_to_the_fact_that` | due to the fact that |
| `owing_to` | owing to |
| `because_of` | because of |
| `for_this_reason` | for this reason |
| `this_leads_to` | this leads to |
| `this_results_in` | this results in |
| `in_response_to` | in response to |

### Examples

| Rule ID | Registered wordings |
| --- | --- |
| `for_example` | for example |
| `for_instance` | for instance |
| `such_as` | such as |
| `in_other_words` | in other words |
| `to_put_it_simply` | to put it simply |
| `to_illustrate` | to illustrate |
| `more_specifically` | more specifically |
| `in_particular` | in particular |
| `that_is_to_say` | that is to say |

### Sequence

| Rule ID | Registered wordings |
| --- | --- |
| `first_of_all` | first of all |
| `first_and_foremost` | first and foremost |
| `to_begin_with` | to begin with |
| `in_the_first_place` | in the first place |
| `following_this` | following this |
| `moving_forward` | moving forward |
| `last_but_not_least` | last but not least |
| `in_the_meantime` | in the meantime |

### Conclusion

| Rule ID | Registered wordings |
| --- | --- |
| `in_conclusion` | in conclusion |
| `to_conclude` | to conclude |
| `in_summary` | in summary |
| `to_summarise` | to summarise, to summarize |
| `to_sum_up` | to sum up |
| `all_in_all` | all in all |
| `in_short` | in short |
| `taking_everything_into_account` | taking everything into account |
| `all_things_considered` | all things considered |
| `at_the_end_of_the_day` | at the end of the day |

### Emphasis

| Rule ID | Registered wordings |
| --- | --- |
| `it_is_important_to_note` | it is important to note, it's important to note |
| `it_is_worth_noting` | it is worth noting, it's worth noting |
| `it_should_be_noted` | it should be noted |
| `it_is_essential_to` | it is essential to, it's essential to |
| `it_is_crucial_to` | it is crucial to, it's crucial to |
| `it_is_imperative_that` | it is imperative that, it's imperative that |
| `of_particular_importance` | of particular importance |
| `a_key_aspect_of` | a key aspect of |
| `a_crucial_role_in` | a crucial role in |
| `plays_a_significant_role` | plays a significant role |
| `cannot_be_overstated` | cannot be overstated, can't be overstated |

### Qualification

| Rule ID | Registered wordings |
| --- | --- |
| `it_could_be_argued` | it could be argued |
| `it_can_be_argued` | it can be argued |
| `it_is_possible_that` | it is possible that, it's possible that |
| `it_is_likely_that` | it is likely that, it's likely that |
| `it_appears_that` | it appears that |
| `it_seems_that` | it seems that |
| `to_some_extent` | to some extent |
| `to_a_certain_extent` | to a certain extent |
| `in_many_cases` | in many cases |
| `generally_speaking` | generally speaking |
| `as_far_as` | as far as |
| `for_the_most_part` | for the most part |
| `may_be_considered` | may be considered |

### Opinion

| Rule ID | Registered wordings |
| --- | --- |
| `i_think` | i think |
| `i_believe` | i believe |
| `i_feel` | i feel |
| `in_my_opinion` | in my opinion |
| `from_my_perspective` | from my perspective |
| `from_my_point_of_view` | from my point of view |
| `as_far_as_i_know` | as far as i know |
| `in_my_experience` | in my experience |
| `i_would_argue` | i would argue, i'd argue |
| `i_would_like_to` | i would like to, i'd like to |

### Academic

| Rule ID | Registered wordings |
| --- | --- |
| `in_terms_of` | in terms of |
| `with_respect_to` | with respect to |
| `with_regard_to` | with regard to |
| `in_relation_to` | in relation to |
| `in_the_context_of` | in the context of |
| `in_accordance_with` | in accordance with |
| `based_on_the_findings` | based on the findings |
| `the_results_indicate` | the results indicate |
| `the_findings_suggest` | the findings suggest |
| `previous_research_has_shown` | previous research has shown |
| `the_purpose_of_this` | the purpose of this |
| `the_extent_to_which` | the extent to which |
| `in_order_to` | in order to |

### Framing

| Rule ID | Registered wordings |
| --- | --- |
| `in_todays_world` | in today's world |
| `in_todays_increasingly` | in today's increasingly |
| `in_todays_rapidly` | in today's rapidly |
| `in_recent_years` | in recent years |
| `in_the_modern_world` | in the modern world |
| `in_an_era_of` | in an era of |
| `in_an_increasingly` | in an increasingly |
| `in_the_realm_of` | in the realm of |
| `in_the_ever_evolving` | in the ever-evolving |
| `in_a_world_where` | in a world where |
| `when_it_comes_to` | when it comes to |
| `at_its_core` | at its core |
| `at_the_heart_of` | at the heart of |

### Rhetorical

| Rule ID | Registered wordings |
| --- | --- |
| `the_question_is` | the question is |
| `the_reality_is` | the reality is |
| `the_truth_is` | the truth is |
| `the_fact_is` | the fact is |
| `heres_the_thing` | here's the thing, here is the thing |
| `lets_take_a_look` | let's take a look, let us take a look |
| `lets_explore` | let's explore, let us explore |
| `lets_dive_into` | let's dive into, let us dive into |
| `imagine_a_world` | imagine a world |
| `think_about_it` | think about it |
| `what_if` | what if |
| `you_might_be_wondering` | you might be wondering |
| `but_what_does_this_mean` | but what does this mean |
