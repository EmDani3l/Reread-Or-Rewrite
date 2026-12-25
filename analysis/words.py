"""Locate written words without changing the original text."""

import re
from collections.abc import Iterator

from .passage import TextSpan
from .references import References, find_references


# One or more letters or digits, including an accent typed as a separate mark.
_PART = r"[^\W_](?:[^\W_]|[\u0300-\u036f])*"

# Only join parts when an apostrophe or hyphen has text on both sides.
# The final three symbols are the hyphen, non-breaking hyphen and ASCII hyphen.
_WORD = rf"#?{_PART}(?:['’‘ʼ‐‑-]{_PART})*"

# Match familiar abbreviations before the ordinary word rule sees the first letter.
DOTTED_INITIALS = r"(?:[A-Za-z]\.)+[A-Za-z]\.?(?!\w)"
_TITLE = r"(?i:Dr|Mr|Mrs|Ms|Prof|Sr|Jr)\."

# Share both patterns with normalisation so the two phases agree on boundaries.
# Recognise simple Big O and little o expressions, including O(n log n).
MATH_EXPRESSION = r"[Oo]\([\w+*/^.−\-]+(?: +[\w+*/^.−\-]+)*\)"
_TECH = rf"(?:[Cc](?:\+\+|#)(?!\w)|{MATH_EXPRESSION})"

# Recognise the boundaries of a formatted number. Its value and category
# belong to Phase 3.5.3. Leave identifiers such as 3D and 21st to _WORD.
_INTEGER = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_NUMBER = rf"(?<!\w)[+-]?[$£€¥]?{_INTEGER}(?:\.\d+)?%?(?!\w|[‐‑-][^\W\d_])"

# Alternatives are tried left to right at each position. A keycap emoji
# contains a digit but must never contribute a written word.
_KEYCAP = r"[0-9]\ufe0f?\u20e3"
_PATTERN = re.compile(
    rf"(?P<keycap>{_KEYCAP})|{_TECH}|{DOTTED_INITIALS}|{_TITLE}|{_NUMBER}|{_WORD}"
)


def _ordinary_spans(text: str, start: int, end: int) -> Iterator[TextSpan]:
    """Search a gap between references using positions in the full passage."""
    in_single_quotes = False
    for match in _PATTERN.finditer(text, start, end):
        if match.lastgroup == "keycap":
            continue
        left, right = match.span()

        # Keep the apostrophe in students' essays, but skip the closing
        # quotation mark in 'these cats'. Internal apostrophes matched in _WORD.
        if left > 0 and text[left - 1] in "'‘":
            in_single_quotes = True
        if right < end and text[right] in "'’":
            if in_single_quotes:
                in_single_quotes = False
            elif text[right - 1] in "sS":
                right += 1
        yield TextSpan(left, right)


def extract_word_spans(
    text: str, refs: References | None = None
) -> tuple[TextSpan, ...]:
    """Return written words in order, counting each URL or email exactly once.

    Supply refs from find_references(text) if the caller already has them.
    Use span.extract(text) for the original spelling and len(spans) for the count.
    """
    if refs is None:
        refs = find_references(text)

    spans: list[TextSpan] = []
    cursor = 0
    for ref in sorted(refs.urls + refs.emails, key=lambda span: span.start):
        spans.extend(_ordinary_spans(text, cursor, ref.start))
        spans.append(ref)
        cursor = ref.end

    spans.extend(_ordinary_spans(text, cursor, len(text)))
    return tuple(spans)