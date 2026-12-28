"""Interpret each written word using its original offsets and aligned tokens."""

import re
from dataclasses import dataclass

from .normalisation import normalise_word
from .passage import LinguisticToken, WordKind
from .words import DOTTED_INITIALS, MATH_EXPRESSION


@dataclass(frozen=True)
class Component:
    text: str
    token: LinguisticToken | None = None


@dataclass(frozen=True)
class Classification:
    kind: WordKind
    parts: tuple[Component, ...]


_NEGATIVE = {
    "don't": "do", "doesn't": "do", "didn't": "do",
    "can't": "can", "cannot": "can", "couldn't": "could",
    "won't": "will", "wouldn't": "would", "shouldn't": "should",
    "isn't": "be", "aren't": "be", "wasn't": "be", "weren't": "be",
    "hasn't": "have", "haven't": "have", "hadn't": "have",
    "mustn't": "must", "needn't": "need", "shan't": "shall",
}
_AUXILIARIES = {
    "i'm": "be", "you're": "be", "we're": "be", "they're": "be",
    "i've": "have", "you've": "have", "we've": "have", "they've": "have",
    "could've": "have", "should've": "have", "would've": "have",
    "might've": "have", "must've": "have",
    **{p + "'ll": "will" for p in ("i", "you", "he", "she", "it", "we", "they")},
}
_PRONOUNS = frozenset("i you he she it we they who what that there where how when".split())
_HYPHEN = re.compile(r"[-‐‑]")
_APOSTROPHE = re.compile(r"['’‘ʼ]")


def _protected(raw: str) -> bool:
    return bool(
        re.fullmatch(MATH_EXPRESSION, raw)
        or re.fullmatch(DOTTED_INITIALS, raw)
        or raw.casefold() in {"c++", "c#"}
        or raw.startswith("#")
        or (any(c.isdigit() for c in raw) and any(c.isalpha() for c in raw))
    )


def classify_word(
    raw: str, start: int, tokens: tuple[LinguisticToken, ...]
) -> Classification:
    """Match components using raw offsets, even when case folding changes length."""
    forms = {(t.span.start, t.span.end): t for t in tokens}

    def part(a: int, b: int) -> Component:
        return Component(raw[a:b], forms.get((start + a, start + b)))

    whole = part(0, len(raw))
    word = normalise_word(raw)
    if _protected(raw):
        return Classification("protected", (whole,))

    if word in _NEGATIVE:
        kind: WordKind = "expanded" if word == "cannot" else "contraction"
        return Classification(kind, (Component(_NEGATIVE[word]), Component("not")))
    if word in _AUXILIARIES:
        return Classification("contraction", (
            Component(word.split("'")[0]), Component(_AUXILIARIES[word])
        ))

    # Multiple contractions and unfamiliar suffixes keep their original form.
    marks = list(_APOSTROPHE.finditer(raw))
    if marks:
        cut = marks[-1].start()
        base, ending = normalise_word(raw[:cut]), normalise_word(raw[cut:])
        suffix = forms.get((start + cut, start + len(raw)))
        if len(marks) > 1 and not (ending == "'s" and suffix and suffix.tag == "POS"):
            return Classification("unresolved", (whole,))
        if ending in {"'s", "'"} and suffix and suffix.tag == "POS":
            return Classification("possessive", (part(0, cut),))
        if ending == "'" and base.endswith("s"):
            stem = part(0, cut)
            if stem.token and stem.token.pos in {"NOUN", "PROPN"}:
                return Classification("possessive", (stem,))
        if ending in {"'s", "'d"}:
            possible = {"be", "have"} if ending == "'s" else {"have", "would"}
            if suffix and suffix.pos == "AUX":
                lemma = normalise_word(suffix.lemma)
                if lemma in possible:
                    return Classification("contraction", (part(0, cut), Component(lemma)))
            if base in _PRONOUNS or (suffix and suffix.pos == "AUX"):
                return Classification("ambiguous_contraction", (whole,))
            return Classification("unresolved", (whole,))
        if whole.token and whole.token.pos == "PROPN":
            return Classification("ordinary", (whole,))
        return Classification("unresolved", (whole,))

    if "-" in word:
        parts = []
        cursor = 0
        for match in _HYPHEN.finditer(raw):
            parts.append(part(cursor, match.start()))
            cursor = match.end()
        parts.append(part(cursor, len(raw)))
        return Classification("compound", tuple(parts))

    return Classification("ordinary", (whole,))
