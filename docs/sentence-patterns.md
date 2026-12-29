# Sentence patterns

`s.phrases.patterns` uses the same [summary and comparison API](predefined-phrases.md)
as fixed phrases. These results describe observable English constructions.
Meaning, rhetorical intent and authorship are outside the scope of the matcher.

## Evidence

For “It's not about speed. It is about accuracy.” the specific family
`not_about_but_about` preserves two anchors (“It's not about”, “It is about”)
and two variable sections (“speed”, “accuracy”). The full match contains
the intervening full stop. Terminal punctuation after the last word is outside
the highlight. This counts as one occurrence. If preprocessing identified two
sentences, both contribute to sentence coverage.

```python
from analysis.preprocessing import prepare_passage
from analysis.descriptive import calculate_passage_statistics

p = prepare_passage("It's not about speed. It is about accuracy.")
s = calculate_passage_statistics(p, check=True)
for m in s.phrases.patterns.matches:
    print(m.key, m.variant, m.sentence_indices, m.paragraph_index)
    print(m.span.extract(p.original_text))
    print([a.extract(p.original_text) for a in m.anchors])
    print([a.extract(p.original_text) for a in m.sections])
```

Each immutable match keeps its rule ID, category, normalised anchor variant,
full source span, anchor spans, section spans, original word and sentence
indices, paragraph index and sentence-opening flag. Variants distinguish
contracted and expanded anchors. Different slot contents and punctuation do
not generate new variants. Source evidence preserves those differences.

## How a match is selected

- Index by first word. Anchor words follow the same strict consecutive-word
  rules as fixed phrases. Each variable contains at least one written word.
- A pair has an opening, X, a second anchor and Y. A clause has an opening,
  X, a required separator and Y. A degree construction takes one immediately
  following word with an eligible Phase 5A adjective token. “More data” does
  not qualify simply because it begins with “more”.
- The default maximum is 20 written words per slot, with a shorter first
  slot for some pairs. The entire match is capped at 50 words. Search for
  the nearest permitted second anchor. End Y at the next punctuation or
  sentence boundary. Reject an overlong slot instead of cutting it to fit.
- Numerical expressions can appear inside slots. Internal punctuation of a
  recognised special number such as `10:30` can remain inside the slot.
  References, missing alignments and structural markers block the search.
  No pattern crosses paragraphs or list items.
- Only the two reframing families allow a full stop between anchors in
  immediately adjacent sentences. Their punctuation set includes a comma,
  semicolon, colon, em dash, en dash, double hyphen and full stop. A full
  stop also works when the stored segmenter retained one sentence.
- Competing templates that share anchor words are ranked by priority, then
  anchor character length, position and key. Independent structures inside
  a slot may coexist. “Rather than waiting, we left” contributes one fixed
  phrase and one clause. Display the two summaries separately.
- Initial rules start at the first written word after any list marker.
  Leading quotation marks do not create written words. A sentence with an
  earlier number or address has already begun.

## Limits and extension

Slots approximate clause extent. Embedded commas can interrupt a valid example.
A match for “from X to Y” can describe movement or abstract progression. The
rules do not infer which interpretation applies. Constructions requiring precise
subject boundaries or several unmarked adjacent variables are deferred.

Edit `PATTERNS` in `analysis/pattern_definitions.py`. Use a unique key, a
category, a display label and explicit opening alternatives. Select a mode,
pivot alternatives when paired, separators, initial requirement and bounds.
Use `adjacent=True` only for a paired rule with a full-stop separator. Empty
separator strings represent ordinary whitespace. Add an independent expected
example for each new family and update `PATTERN_VERSION`. Run
`python -m unittest discover -s tests`.

## Catalogue

Version 1.0.0 includes 22 templates. Limits are in written words.

### Contrast

| Rule ID | Structure | Initial only | X / Y limits | Separators |
| --- | --- | --- | --- | --- |
| `not_about_but_about` | It's not about X, it's about Y | No | 20 / 20 | `,` `;` `:` `—` `–` `--` `.` |
| `not_its` | It's not X, it's Y | No | 20 / 20 | `,` `;` `:` `—` `–` `--` `.` |
| `not_only_but_also` | Not only X but also Y | No | 20 / 20 | space `,` |
| `not_just_but` | Not just X but Y | No | 20 / 20 | space `,` |
| `not_but` | Not X but Y | No | 20 / 20 | space `,` |
| `rather_than_clause` | Rather than X, Y | Yes | 20 / 20 | `,` `—` |
| `instead_of_clause` | Instead of X, Y | Yes | 20 / 20 | `,` `—` |

### Parallel

| Rule ID | Structure | Initial only | X / Y limits | Separators |
| --- | --- | --- | --- | --- |
| `both_and` | Both X and Y | No | 12 / 20 | space |
| `either_or` | Either X or Y | No | 12 / 20 | space |
| `neither_nor` | Neither X nor Y | No | 12 / 20 | space |
| `whether_or` | Whether X or Y | No | 20 / 20 | space |
| `from_to` | From X to Y | No | 12 / 20 | space |
| `more_more` | The more X, the more Y | Yes | 20 / 20 | `,` `—` |
| `more_less` | The more X, the less Y | Yes | 20 / 20 | `,` `—` |

### Conditional

| Rule ID | Structure | Initial only | X / Y limits | Separators |
| --- | --- | --- | --- | --- |
| `if_then` | If X, then Y | Yes | 20 / 20 | `,` space |
| `although_clause` | Although X, Y | Yes | 20 / 20 | `,` |
| `while_clause` | While X, Y | Yes | 20 / 20 | `,` |
| `even_if_clause` | Even if X, Y | Yes | 20 / 20 | `,` |

### Framing

| Rule ID | Structure | Initial only | X / Y limits | Separators |
| --- | --- | --- | --- | --- |
| `key_to_is` | The key to X is Y | No | 20 / 20 | space |
| `one_of_is` | One of the X is Y | No | 20 / 20 | space |

### Degree

| Rule ID | Structure | Initial only | X / Y limits | Separators |
| --- | --- | --- | --- | --- |
| `comparative_adj` | More or less + adjective | No | 1 | space |
| `superlative_adj` | Most or least + adjective | No | 1 | space |

Opening alternatives for the two reframing families are “it's not”, “it is not”
and “it isn't”, with “about” added in the specific family. Their second anchor
uses “it's” or “it is” with the same rule for “about”. The “not just” template
accepts “but also” or “but”. The two degree templates accept “more” or “less”
and “most” or “least” respectively.
