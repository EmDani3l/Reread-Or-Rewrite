# Phase 3.5.2 · Word normalisation

Word extraction tells us where a word appears. Normalisation gives us comparison forms without changing the original. The examples below use the existing Phase 3.5.1 project with the updated `analysis/words.py`.

## Try the two views

Start Python from the repository root with the virtual environment active.

```python
from analysis.normalisation import normalise_word, normalise_content_word
from analysis.words import extract_word_spans

text = "COLOUR, colour, color. U.S.A. USA. Café cafe. O(n) o(n)."
for span in extract_word_spans(text):
    original = span.extract(text)
    print(original, normalise_word(original), normalise_content_word(original))
```

| Original | Wording | Content at this stage |
| --- | --- | --- |
| COLOUR | colour | color |
| colour | colour | color |
| color | color | color |
| U.S.A. | u.s.a. | usa |
| USA | usa | usa |
| Café | café | café |
| cafe | cafe | cafe |
| O(n) | O(n) | O(n) |
| o(n) | o(n) | o(n) |

Each function accepts **one extracted word**. The content result is an intermediate form. Later phases will expand contractions, split eligible compounds, remove stop words and exclude recognised numbers and references from comparisons.

## How the code works

1. **Extract first.** Keep the original text and its `TextSpan` offsets for highlighting. For example, `Straße` has six characters and its comparison form `strasse` has seven. Slicing the original with the new length would include a character from outside the word.
2. **Apply NFC.** Python’s `normalize("NFC", word)` makes a separately typed accent equivalent to a precomposed character. It keeps accents and superscripts. `O(n²)` and `O(n2)` stay distinct.
3. **Protect mathematical notation.** `re.fullmatch(MATH_EXPRESSION, word)` checks the entire word. The pattern starts with `[Oo]`, which accepts uppercase or lowercase O. A match returns early, preserving case even inside the parentheses. It handles simple expressions such as `o(N log N)`. Nested expressions need a more advanced parser.
4. **Standardise punctuation.** `str.maketrans` creates a lookup table. `.translate()` maps selected apostrophes and hyphens to their ordinary keyboard forms. The extractor now keeps `don‘t` together even when the opening curly quote was used inside the contraction.
5. **Fold case.** `.casefold()` also handles forms such as `Straße` and `STRASSE`. A final NFC pass keeps the result consistent after folding.
6. **Build the content form.** Only dotted initialisms lose their dots. A decimal or title such as `3.14` or `Dr.` keeps its dot. `BRITISH_TO_AMERICAN.get(wording, wording)` returns the mapped form when present and the original wording form otherwise. American spelling is an internal matching convention. The displayed passage stays as written.

## Compare spelling habits

```python
from analysis.normalisation import compare_spellings

texts = [
    "We analyse colour and behaviour.",
    "We analyze color and behavior.",
    "Colour, colour, color.",
]
for i, result in enumerate(compare_spellings(texts), start=1):
    print(i, result.british_count, result.american_count,
          result.distinct_variants, result.mixed_pairs)
```

Expected results, with columns in the same order as the print statement.

| Passage | British occurrences | American occurrences | Distinct forms | Pairs used both ways |
| --- | ---: | ---: | ---: | --- |
| 1 | 3 | 0 | 3 | None |
| 2 | 0 | 3 | 3 | None |
| 3 | 2 | 1 | 2 | colour / color |

For one passage, call `spelling_summary(text)`. Its `.british` and `.american` counters hold counts for each recognised spelling. The summary counts forms before converting them to content keys. Counting after conversion would lose the distinction.

### Interpretation and limits

- The 40 starter pairs are exact whole-word matches. The counts omit unlisted forms and parts of compounds. URLs and emails are skipped. A count of zero means no listed form was found.
- Spelling conventions overlap. Some British writers use forms such as `organization`. The two labels group spellings for comparison and cannot identify the writer's nationality.
- The summary reports both spellings in one passage even if quoted material explains the difference. Treat a mixed pair as an observation.
- The current rules do not distinguish `US` from `us` or expand `AI` to `artificial intelligence`. Both decisions require context.
- To add a pair, edit `BRITISH_TO_AMERICAN` and add a test. Keep the mapping one-to-one so a mixed pair remains unambiguous.

## Verify in PowerShell

Exit the Python interpreter with `exit()`, then run the following.

```powershell
python -m pytest tests/test_normalisation.py -v
python -m pytest -v
```

Expect 16 new tests and 51 total with the previous phases. The normalisation module uses only the Python standard library and existing local modules.