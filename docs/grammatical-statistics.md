# Grammatical statistics · Phase 5A

Statistics version `1.1.0` adds `grammar` to every passage returned by the
[statistics API](statistics.md). Existing window sizes, preprocessing versions,
input limits and frequency units retain their meanings. No new model is needed.
The example below shows how a future results page can read these values.

```python
from analysis.descriptive import calculate_run_statistics
from analysis.run import prepare_run

run = prepare_run(["The large house stood nearby.", "A larger house stood nearby."])
if run.is_valid:
    report = calculate_run_statistics(run, check=True)
    for p, s in zip(run.passages, report.passages, strict=True):
        g = s.grammar
        adjectives = g.adjectives
        print(adjectives.total, adjectives.distinct_forms, adjectives.distinct_lemmas)
        print(adjectives.forms.counts, adjectives.lemmas.counts)
        print(g.parts.pos.rate("ADJ", 25), g.parts.pos.share("ADJ"))
        print(g.composition.lexical_density)
        print(g.sentences.category("ADJ").counts.mean)
        print([a.extract(p.original_text) for a in adjectives.lemmas.spans("large")])
```

## Three different counts

1. `g.parts.raw_pos` counts every stored linguistic token under its coarse tag.
   A missing tag is recorded as X. Preprocessing already omits spaces.
2. `g.parts.pos` counts eligible tokens, including grammatical stop words.
   `g.parts.excluded` records one reason for each excluded token. Precedence is
   list marker, reference, recognised numerical component, space, punctuation,
   symbol and unknown tag. A token overlapping a protected span is removed in
   full. Recognised range endpoints use Phase 3 exclusion spans, allowing
   grammatical connectors to remain. An unmatched model NUM tag remains
   visible in the other class. It never creates a numerical expression.
3. Rates per 10 and 25 use all original written words. Percentages from
   `g.parts.pos.share` use the eligible grammatical token count. For example,
   if “I don't write.” has four eligible tokens and three written words, a
   single main verb represents 25% of tokens and 10/3 occurrences per 10 words.

Each `g.parts.tokens` item has a zero-based `token_index`, source `span`,
`word_indices`, optional `sentence_index`, normalised `form` and `lemma`,
coarse `pos`, detailed `tag` and optional `exclusion`. Count tokens once,
including a token shared by two written words. A split contraction can link
several tokens to the same word. Raw spelling is available via
`span.extract(p.original_text)`, with an exclusive end offset. Use the word
indices for highlighting entire contractions. Missing lemmas and the legacy
pronoun placeholder fall back to the normalised form. Keep accents and
spelling variants according to the wording rules.

## Parts of speech

`g.parts.category("ADJ")` and `g.adjectives` refer to the same summary.
Each eligible POS has `total`, `distinct_forms`, `distinct_lemmas`,
`repeated_form_occurrences` and `repeated_lemma_occurrences`. Repeated
occurrences exclude the first use of each key. The `forms`, `lemmas` and
`tags` tables provide ranked counts, rates and token spans. For instance,
“large larger largest large” with lemma “large” has four uses, three forms,
one lemma and three repeated lemma occurrences.

| POS | Detail |
| --- | --- |
| NOUN, PROPN | Separate common and proper nouns. `number` groups NN and NNP as singular, NNS and NNPS as plural. |
| VERB, AUX | Main and auxiliary verbs stay separate. `tags` includes VB, VBD, VBG, VBN, VBP, VBZ and MD when present. |
| ADJ | `degree` uses JJ, JJR and JJS for base, comparative and superlative. |
| ADV | `degree` uses RB, RBR, RBS and WRB for base, comparative, superlative and wh. |
| PRON, DET, ADP, PART | Pronouns, determiners, adpositions and particles. |
| CCONJ, SCONJ | Coordinating and subordinating conjunctions. |
| INTJ, NUM | Interjections and remaining numeral tags. |

Unrecognised subtypes use `other`. `g.parts.ly_adverbs` ranks adverb forms
ending in “ly”. `ly_percentage` uses all eligible adverbs. A tagged adjective
such as “friendly” contributes nothing to this measure. Grammatical tags
alone cannot establish complete sentence tense. Multi-word degree patterns
such as “more important” belong to Phase 5B.

## Word groups

The one-word rules in `analysis/word_groups.py` use token forms and grammatical
context. All tables below are under `g.groups`. Use `.spans(key)` for exact
matches and `.rate(key, 10)` or `.rate(key, 25)` for comparable frequencies.

| Table | Interpretation |
| --- | --- |
| `personal_references` | Personal pronouns plus possessive determiners such as “our”. |
| `personal_pronouns` | Classified personal pronouns, including reflexives. `personal_share("first_plural")` uses this denominator. |
| `pronoun_types` | Personal, possessive determiner, reflexive, demonstrative, indefinite, interrogative, ambiguous wh and other. |
| `conjunctions` | Surface frequencies of CCONJ and SCONJ together. Use the POS summaries for separate breakdowns. |
| `linking` and `linking_forms` | Linking function and form. Functions include addition, contrast, consequence, sequence, emphasis, comparison and conclusion. Context-dependent forms such as “since” are retained separately. |
| `modals` | Verb or auxiliary with tag MD and a recognised modal form or lemma. Contraction fragments such as “wo” in “won't” count under “will”. |
| `style` | Possibility, probability, certainty, intensifier, mitigator and negation markers. |

Personal reference keys are `first_singular`, `first_plural`, `second`,
`third_singular` and `third_number_unspecified`. The last includes “they”
and related forms because the referent may be singular or plural. The first
eligible wh-pronoun in sentence-initial position with a final question mark
is treated as interrogative. Other wh-pronouns retain an ambiguous label.
The model's PRON, DET and PRP$ annotations help distinguish “her” in
“I saw her” and “her report”.

Groups can overlap. For example, “particularly” may signal emphasis and
intensification. These are counts of candidate markers. They do not establish
intended certainty, formality, quality or authorship. User labels have no
effect on the calculations.

## Composition and sentences

`g.composition.classes` partitions eligible tokens into lexical (NOUN, PROPN,
VERB, ADJ, ADV), function (AUX, PRON, DET, ADP, CCONJ, SCONJ, PART) and other.
`lexical_density` and `function_percentage` use all eligible tokens. Six
lexical tokens out of eight give 75% density. `noun_percentage` includes
proper nouns. Use `g.parts.pos.share("VERB")` and similarly ADJ or ADV for
other proportions. `noun_to_verb`, `adjective_to_noun` and `adverb_to_verb`
are plain ratios. Verbs in these ratios exclude auxiliaries. Missing
denominators give `None`. Round only for display.

`g.sentences.category("ADJ").counts` is a distribution in original sentence
order, including zero counts. It supplies values, mean, median, minimum,
maximum and population standard deviation. The category also reports
`with_count`, `without_count`, `with_percentage`, `without_percentage` and
`unassigned`. The latter counts eligible tokens outside recognised sentences.
They remain in passage totals. Zero sentences give unavailable percentages.

`opening_pos` and `opening_words` under `g.sentences` skip list markers,
quotes, references and other excluded material except numerical openings.
A leading recognised numerical component gets NUM. Opening words retain
the whole written span when available, including the contraction in “We're”.
If there is no eligible opening the POS label is `none` with a sentence span
and no fabricated opening word.

## Verification

Run `python -m unittest discover -s tests`. The hand-labelled tests check
counting rules independently of model predictions. The pipeline tests use
the installed English model. The optional `check=True` also checks source
positions, tag distributions, denominators, group membership, category totals,
composition and sentence assignments. No check reruns spaCy. The existing
`python -m benchmarks.statistics --repeat 5` command includes grammar in its
Stats column. Compare against the Phase 4D baseline on the same machine.
