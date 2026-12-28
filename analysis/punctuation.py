"""Source-preserving punctuation classification for a Phase 3.6B passage."""

import re
from collections import Counter
from dataclasses import replace
from typing import Literal
from unicodedata import category

from .passage import (
    ProcessedPassage, PunctuationMark, PunctuationPair, PunctuationSequence, TextSpan,
)
from .references import find_references
from .words import DOTTED_INITIALS, MATH_EXPRESSION


VERSION = "en-3.6C-1"
_HYPHENS = "-‐‑"
_DASHES = _HYPHENS + "–—"
_SINGLE = "'‘’ʼ"
_QUOTES = _SINGLE + '"“”'
_OPEN = {"(": ")", "[": "]", "{": "}", "‘": "’", "“": "”", "'": "'", '"': '"'}
_CLOSE = frozenset(_OPEN.values())
_CATEGORIES = {
    ".": "full_stop", ",": "comma", ":": "colon", ";": "semicolon",
    "!": "exclamation", "?": "question", "…": "ellipsis",
    "/": "slash", "\\": "backslash", "–": "en_dash", "—": "em_dash",
    "−": "minus", "•": "bullet", "&": "ampersand", "#": "hash",
    "%": "percent", "@": "at_sign", "+": "plus", "=": "equals",
    **dict.fromkeys(_HYPHENS, "hyphen"),
    **dict.fromkeys("()", "parenthesis"),
    **dict.fromkeys("[]", "square_bracket"),
    **dict.fromkeys("{}", "curly_bracket"),
    **dict.fromkeys(_SINGLE, "single_quote"),
    **dict.fromkeys('"“”', "double_quote"),
}
_PROSE = {"sentence", "dash", "ellipsis", "open_quote", "close_quote",
          "open_bracket", "close_bracket", "slash"}
_ABBREVIATION = re.compile(
    r"(?<!\w)(?:(?:mr|mrs|ms|dr|prof|sr|jr|etc|vs|fig|dept|inc|approx)\."
    r"|(?:[a-z]\.){2,})(?!\w)", re.IGNORECASE
)
_RUNS = re.compile(r"\.{3,}|…+|[?!]{2,}|--+|[,;:]{2,}|\.{2}")
_ELISION = re.compile(r"['’]\d{2}s\b", re.IGNORECASE)
_MEASUREMENT = re.compile(r"""(?<!\w)\d+(['’′])\s*\d+(["”″])""")
_ARITHMETIC = re.compile(r"(?<=\d)[ \t]*([-−+*/×÷=])[ \t]*(?=\d)")
_NEGATIVE = re.compile(r"(?<!\w)[-−+](?=\d)")


def _category(ch: str) -> str:
    if ch in _CATEGORIES:
        return _CATEGORIES[ch]
    typ = category(ch)
    if typ == "Sc":
        return "currency"
    return "symbol" if typ.startswith("S") else "other"


def _number_role(text: str, i: int, span: TextSpan, kind: str) -> str:
    ch = text[i]
    if category(ch) == "Sc":
        return "currency"
    if ch == "%":
        return "percentage"
    if ch == ",":
        return "numeric_separator"
    if ch == ".":
        if i > span.start and i + 1 < span.end and text[i-1].isdigit() and text[i+1].isdigit():
            return "date_separator" if "date" in kind else "decimal"
        return "abbreviation" if text[i-1:i].isalpha() else "numeric_separator"
    if ch in "+−" + _DASHES:
        if i == span.start or (i > span.start and category(text[i-1]) == "Sc"):
            return "numeric_sign"
        if "date" in kind:
            return "date_separator"
        if ch in _HYPHENS and text[i-1].isalpha() and text[i+1:i+2].isalpha():
            return "numeric_hyphen"
        return "range_separator"
    if ch in "/:":
        for name in ("date", "time", "ratio", "fraction"):
            if name in kind:
                return name + "_separator"
    return "numeric_separator"


def _contexts(passage: ProcessedPassage, positions: set[int]) -> dict[int, str]:
    """Assign only punctuation positions. First matching context wins."""
    text = passage.original_text
    roles: dict[int, str] = {}

    def reserve(span: TextSpan, role: str) -> None:
        for i in range(span.start, span.end):
            if i in positions:
                roles.setdefault(i, role)

    refs = find_references(text)
    for span in refs.urls:
        reserve(span, "url")
    for span in refs.emails:
        reserve(span, "email")

    for group in (passage.numbers, passage.special_numbers):
        for number in group:
            span = number.span
            kind = str(getattr(number, "kind", getattr(number, "category", ""))).lower()
            for i in range(span.start, span.end):
                if i in positions and i not in roles:
                    roles[i] = _number_role(text, i, span, kind)

    for marker in passage.list_markers:
        reserve(marker.span, "list_marker")

    for index, word in enumerate(passage.words):
        span = word.span
        raw = span.extract(text)
        kind = passage.word_kinds[index] if index < len(passage.word_kinds) else ""
        if re.fullmatch(MATH_EXPRESSION, raw):
            reserve(span, "mathematical")
        elif re.fullmatch(DOTTED_INITIALS, raw):
            reserve(span, "abbreviation")
        elif kind == "protected":
            reserve(span, "identifier")
        else:
            for i in range(span.start, span.end):
                if i not in positions or i in roles:
                    continue
                if text[i] in _HYPHENS:
                    roles[i] = "compound_hyphen"
                elif text[i] in _SINGLE:
                    if word.is_contraction or kind in {"contraction", "ambiguous_contraction"}:
                        roles[i] = "contraction"
                    elif (kind == "possessive" and span.end - i <= 2
                          and text[i+1:span.end].casefold() in {"", "s"}):
                        roles[i] = "possessive"
                    elif i + 1 < span.end:
                        name = (i == span.start + 1 and text[span.start] in {"O", "D"}
                                and text[i+1].isupper())
                        roles[i] = ("ambiguous_apostrophe" if kind == "unresolved" and not name
                                    else "word_apostrophe")

    for match in _ABBREVIATION.finditer(text):
        reserve(TextSpan(*match.span()), "abbreviation")
    for match in _MEASUREMENT.finditer(text):
        for group_number in (1, 2):
            roles.setdefault(match.start(group_number), "possible_measurement")
    for match in _ELISION.finditer(text):
        roles.setdefault(match.start(), "elision")
    for match in _ARITHMETIC.finditer(text):
        roles.setdefault(match.start(1), "arithmetic")
    for match in _NEGATIVE.finditer(text):
        roles.setdefault(match.start(), "numeric_sign")
    return roles


def _spacing(text: str, start: int, end: int) -> str:
    before = start > 0 and text[start-1].isspace()
    after = end < len(text) and text[end].isspace()
    if before and after:
        return "both"
    return "before" if before else "after" if after else "neither"


def _sequences(text: str, roles: dict[int, str]) -> tuple[PunctuationSequence, ...]:
    # Gaps split runs, so protected characters can never become part of an ellipsis.
    masked = "".join(" " if i in roles else ch for i, ch in enumerate(text))
    result = []
    for match in _RUNS.finditer(masked):
        raw = match.group()
        start, end = match.span()
        spacing = None
        if raw.startswith("-"):
            kind, role = "double_hyphen" if len(raw) == 2 else "dash_run", "dash"
            spacing = _spacing(text, start, end)
        elif raw.startswith("…") or raw.startswith("..."):
            kind = "ellipsis" if raw in {"…", "..."} else "extended_ellipsis"
            role = "ellipsis"
        else:
            kind, role = "repeated" if len(set(raw)) == 1 else "mixed", "sentence"
        for i in range(start, end):
            roles[i] = role
        result.append(PunctuationSequence(TextSpan(start, end), kind, spacing))
    return tuple(result)


def _pair_delimiters(
    text: str, roles: dict[int, str]
) -> tuple[PunctuationPair, ...]:
    """Use one stack for nested quotes and brackets. Never create crossing pairs."""
    pairs: list[PunctuationPair] = []
    stack: list[tuple[str, int]] = []
    for i, ch in enumerate(text):
        if i in roles or (ch not in _OPEN and ch not in _CLOSE):
            continue
        span = TextSpan(i, i + 1)
        matches = bool(stack and stack[-1][0] == ch)
        if ch in _SINGLE and not matches and i > 0 and text[i-1] in "sS" and ch in "'’":
            # An unsupported plural possessive should not invent a quotation pair.
            if i + 1 < len(text) and text[i+1].isspace():
                roles[i] = "ambiguous_apostrophe"
                continue
        if ch in "'\"":
            # A straight quote can open or close. Prefer the current matching pair.
            opens = not matches and (i == 0 or text[i-1].isspace() or text[i-1] in "([{—–‘“:=\"'")
        else:
            opens = ch in _OPEN
        family = "quote" if ch in _QUOTES else "bracket"
        if opens:
            roles[i] = "open_" + family
            stack.append((_OPEN[ch], len(pairs)))
            pairs.append(PunctuationPair(_category(ch), span, None, len(stack)))
        else:
            roles[i] = "close_" + family
            if matches:
                _, index = stack.pop()
                pairs[index] = replace(pairs[index], closing=span)
            else:
                pairs.append(PunctuationPair(_category(ch), None, span, len(stack) + 1))
    return tuple(pairs)


def _terminals(passage: ProcessedPassage, roles: dict[int, str]) -> set[int]:
    text = passage.original_text
    result = set()
    for sentence in passage.sentences:
        i = sentence.end - 1
        while i >= sentence.start and (
            text[i].isspace() or roles.get(i) in {"close_quote", "close_bracket"}
        ):
            i -= 1
        if (i >= sentence.start and text[i] in ".?!…"
                and roles.get(i) in {"sentence", "ellipsis", "abbreviation"}):
            result.add(i)
    return result


def classify_punctuation(passage: ProcessedPassage) -> ProcessedPassage:
    """Add punctuation metadata, leaving the existing linguistic analysis intact."""
    text = passage.original_text
    positions = [i for i, ch in enumerate(text)
                 if ch in _CATEGORIES or category(ch)[0] in "PS"]
    roles = _contexts(passage, set(positions))
    sequences = _sequences(text, roles)
    pairs = _pair_delimiters(text, roles)
    spacing = {i: seq.spacing for seq in sequences if seq.spacing is not None
               for i in range(seq.span.start, seq.span.end)}
    for i in positions:
        if i in roles:
            continue
        ch = text[i]
        if ch in ".,?!:;":
            roles[i] = "sentence"
        elif ch in _DASHES:
            roles[i] = "dash"
            spacing[i] = _spacing(text, i, i + 1)
        elif ch in "/\\":
            roles[i] = "slash"
        elif ch in _SINGLE:
            roles[i] = "ambiguous_apostrophe"
        elif ch in "@#%&*+=−" or category(ch).startswith("S"):
            roles[i] = "symbol"
        else:
            roles[i] = "unresolved"

    terminals = _terminals(passage, roles)
    marks = []
    for i in positions:
        role = roles[i]
        name = _category(text[i])
        if text[i] in _SINGLE and role not in {"open_quote", "close_quote"}:
            name = "apostrophe"
        marks.append(PunctuationMark(
            TextSpan(i, i + 1), role, name, role in _PROSE, i in terminals, spacing.get(i)
        ))
    return replace(passage, punctuation=tuple(marks), punctuation_sequences=sequences,
                   punctuation_pairs=pairs, punctuation_version=VERSION)


def punctuation_counts(
    passage: ProcessedPassage,
    view: Literal["raw", "prose", "specialised"] = "prose",
) -> Counter[str]:
    """Raw characters, prose categories, or non-prose roles. No rate calculation."""
    if view == "raw":
        return Counter(m.span.extract(passage.original_text) for m in passage.punctuation)
    if view == "specialised":
        return Counter(m.role for m in passage.punctuation if not m.is_prose)
    if view != "prose":
        raise ValueError("Expected raw, prose or specialised.")
    counts: Counter[str] = Counter()
    grouped = set()
    for seq in passage.punctuation_sequences:
        if seq.kind in {"ellipsis", "extended_ellipsis", "double_hyphen", "dash_run"}:
            counts["ellipsis" if "ellipsis" in seq.kind else seq.kind] += 1
            grouped.update(range(seq.span.start, seq.span.end))
    for mark in passage.punctuation:
        if mark.is_prose and mark.span.start not in grouped:
            counts[mark.category] += 1
    return counts
