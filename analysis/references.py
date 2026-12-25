"""Locate common web and email addresses without modifying the original text."""

import re
from dataclasses import dataclass, replace

from .passage import ProcessedPassage, TextSpan


# This recognises addresses in prose. It does not check whether they exist.
_DOMAIN = r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}(?![\w-])"
_REFERENCE = re.compile(
    r"(?<![\w@])"
    rf"(?P<email>[a-z0-9._%+-]{{1,64}}@{_DOMAIN})"
    r"|(?<![\w@.])"
    rf"(?P<url>https?://[^\s<>\"“”]+|{_DOMAIN}(?:[/?#][^\s<>\"“”]*)?)",
    re.IGNORECASE | re.ASCII,
)


@dataclass(frozen=True)
class References:
    urls: tuple[TextSpan, ...]
    emails: tuple[TextSpan, ...]


def find_references(text: str) -> References:
    """Return original offsets, leaving trailing sentence punctuation outside."""
    urls = []
    emails = []
    for match in _REFERENCE.finditer(text):
        value = match.group().rstrip(".,;:!?…'’")
        # Preserve balanced parentheses in URLs such as /wiki/Apple_(fruit).
        for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")):
            excess = value.count(closing) - value.count(opening)
            if excess > 0:
                trailing = len(value) - len(value.rstrip(closing))
                value = value[:len(value) - min(excess, trailing)]
        span = TextSpan(match.start(), match.start() + len(value))
        if match.lastgroup == "email":
            emails.append(span)
        else:
            urls.append(span)
    return References(tuple(urls), tuple(emails))


def exclude_references(passage: ProcessedPassage, refs: References) -> ProcessedPassage:
    """Exclude address words from both views while preserving phrase breaks."""
    spans = iter(sorted(refs.urls + refs.emails, key=lambda span: span.start))
    current = next(spans, None)
    if current is None:
        return passage

    words = []
    for word in passage.words:
        while current and current.end <= word.span.start:
            current = next(spans, None)
        if current and current.start < word.span.end:
            word = replace(word, wording=None, content_terms=())
        words.append(word)
    return replace(passage, words=tuple(words))