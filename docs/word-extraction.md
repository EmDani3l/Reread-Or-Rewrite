# Phase 3.5.1 · Finding written words with regular expressions

Start in the repository root. Run `python` in your active virtual environment, then enter the Python examples below in order. Press Enter on a blank line after a loop. Each example can also run in a Python file.

## 1. Explore the result

~~~python
from analysis.words import extract_word_spans

text = "We don’t publish AI-generated reports."
spans = extract_word_spans(text)
for span in spans:
    print(span.start, span.end, span.extract(text))
~~~

~~~text
0 2 We
3 8 don’t
9 16 publish
17 29 AI-generated
30 37 reports
~~~

Python includes the starting position and stops just before the end position. The slice `text[3:8]` returns `don’t`. The final full stop sits outside the last word. `len(spans)` gives the written word count.

We preserve the spelling and the position of every occurrence. A later phase can turn `don’t` into the content term `not` and still highlight the correct original characters. Word spans and spaCy tokens serve different purposes.

## 2. Start with a smaller pattern

~~~python
import re

sample = "We don't use AI-generated drafts."
print(re.findall(r"[^\W_]+", sample))
~~~

~~~text
['We', 'don', 't', 'use', 'AI', 'generated', 'drafts']
~~~

- The `r` before the quotes makes a raw Python string. Python passes the backslashes through to the regular expression engine.
- `[ ]` matches one character from a set. A `^` at the start of the set excludes the characters inside.
- `\w` matches a Unicode word character, including underscores. `\W` means the opposite. Excluding both `\W` and `_` leaves Unicode alphanumeric characters.
- `+` repeats the preceding item one or more times.

The first experiment splits both the contraction and the compound. Build up the pattern to keep them together.

~~~python
part = r"[^\W_]+"
word = rf"{part}(?:['’‐‑-]{part})*"
print(re.findall(word, sample))
~~~

~~~text
['We', "don't", 'use', 'AI-generated', 'drafts']
~~~

Read the pattern from left to right. First take a word part. Next take zero or more pairs consisting of a connector and another part.

| Syntax | Meaning in this example |
| --- | --- |
| rf"..." | A raw string with Python expressions inserted between braces. |
| {part} | Inserts the text of the smaller regular expression. |
| (?:...) | Groups several items into one unit without capturing a separate result. |
| ['’‐‑-] | Matches a straight or curly apostrophe, an ordinary hyphen, a non-breaking hyphen or an ASCII hyphen. The ASCII hyphen goes last to avoid defining a character range. |
| * | Repeats the entire group zero or more times. |

For `state-of-the-art`, the initial part is `state`. The repeated group matches `-of`, `-the` and `-art`. A trailing hyphen cannot complete that group, so it stays outside the word.

The file uses a slightly longer version of the part pattern.

~~~python
_PART = r"[^\W_](?:[^\W_]|[\u0300-\u036f])*"
_WORD = rf"#?{_PART}(?:['’‐‑-]{_PART})*"
~~~

The first character must be alphanumeric. Each later character may be alphanumeric or a combining mark in the indicated Unicode range. This keeps a separately typed accent attached to the letter in `café`. The vertical bar means “or”. The optional `#?` keeps the hash in `#Singapore`.

## 3. Recognise special forms first

~~~python
print(re.findall(r"C|C\+\+", "C++"))
print(re.findall(r"C\+\+|C", "C++"))
~~~

The first result is `['C']`. The second is `['C++']`. At the same position, Python tries alternatives from left to right. Once one succeeds, it does not keep searching for a longer alternative there. That is why the final pattern tries technical terms, abbreviations and formatted numbers before ordinary words.

### Technical terms

~~~python
_TECH = r"(?:[Cc](?:\+\+|#)(?!\w)|O\([\w+*/^.\-]+(?: +[\w+*/^.\-]+)*\))"
~~~

- `[Cc]` accepts either case. Outside a character set, `\+` matches a literal plus sign. The first alternative recognises `C++` or `C#`.
- `(?!\w)` is a negative lookahead. It checks that the next character is not a word character, without consuming it.
- `O\(` and `\)` match an uppercase O and literal parentheses. The inner set allows word characters and common mathematical symbols. The repeated group admits space-separated parts in `O(n log n)`. Nested mathematical expressions are beyond this initial rule.

### Initials and titles

~~~python
_INITIALS = r"(?:[A-Za-z]\.)+[A-Za-z]\.?(?!\w)"
_TITLE = r"(?i:Dr|Mr|Mrs|Ms|Prof|Sr|Jr)\."
~~~

`[A-Za-z]` matches one English letter, `\.` is a literal full stop and `\.?` makes the final full stop optional. For `U.S.A.`, the repeated group takes `U.` and `S.` and the remaining pattern takes `A.`. The `(?i:...)` group ignores case for the listed titles. The word span includes the dot in `Dr.`. The later normalisation step decides how `U.S.A.` compares to `USA`.

### Numbers

~~~python
_INTEGER = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_NUMBER = rf"(?<!\w)[+-]?[$£€¥]?{_INTEGER}(?:\.\d+)?%?(?!\w|[‐‑-][^\W\d_])"
~~~

Read `$1,000.50` as an optional currency symbol, a grouped integer and an optional decimal part.

- `\d` means a decimal digit. `{1,3}` means one to three occurrences. `{3}` means exactly three.
- The integer's first alternative accepts `1,000` and `1,000,000`. The second accepts an ungrouped sequence such as `1234`.
- `(?<!\w)` checks that the preceding character is not a word character. `[+-]?` allows an optional sign. The currency and percentage symbols are optional too.
- The final lookahead prevents a numeric prefix from taking only the `3` in `3D` or the `20` in `20-year-old`. The ordinary word rule can then handle the whole expression.
- Recognising a number's boundary does not calculate its value. `forty three` stays two written words until a later phase groups them as one numerical expression.

## 4. Recover the original positions

~~~python
for match in re.finditer(word, sample):
    print(match.span(), match.group())
~~~

`findall` was useful for experimenting. `finditer` gives a match object for each occurrence. Its `span()` gives the start and end, and `group()` gives the matched substring.

The project compiles the combined pattern once with `re.compile`. The group `(?P<keycap>...)` names the digit emoji pattern. When `match.lastgroup` is `keycap`, the loop skips the emoji. A small Python rule checks common plural possessives and closing quotation marks. Ambiguous or nested quotes can still need context.

## 5. Reuse the reference detector

~~~python
from analysis.references import find_references

text = "Email a+b@example.org or visit https://example.org/a?x=43."
refs = find_references(text)
spans = extract_word_spans(text, refs)
print([span.extract(text) for span in spans])
~~~

~~~text
['Email', 'a+b@example.org', 'or', 'visit', 'https://example.org/a?x=43']
~~~

The extractor searches the gaps between known references. It inserts each reference span once and moves the cursor to its end. Searching the full string with start and end positions keeps every offset relative to the original passage.

URLs and emails each count as one written word. In the vocabulary stage, their terms will be excluded using the existing reference rules.

## 6. Verify

Exit Python with `exit()` and run these commands from the repository root.

~~~powershell
python -m pytest tests/test_words.py -v
python -m pytest -v
~~~

The new file has 14 tests. With the 21 tests from earlier phases, the expected total is 35. This phase needs only Python's standard library and the project's existing passage and reference modules.