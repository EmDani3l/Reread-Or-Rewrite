"""Leftmost, longest whole-phrase matching with a cached prefix tree."""

from dataclasses import dataclass, field
from functools import lru_cache

from .phrase_definitions import PHRASES, PhraseRule
from .phrase_matching import Match, Word, literal, make_match, together, validate_header


@dataclass
class _Node:
    children: dict[str, "_Node"] = field(default_factory=dict)
    hit: tuple[PhraseRule, str] | None = None


@lru_cache(maxsize=8)
def _index(rules: tuple[PhraseRule, ...]) -> _Node:
    root = _Node()
    keys: set[str] = set()
    for rule in rules:
        validate_header(rule.key, rule.category, rule.label, keys)
        if not rule.variants:
            raise ValueError("A phrase needs at least one variant.")
        for variant in rule.variants:
            forms = literal(variant)
            if len(forms) < 2:
                raise ValueError("A fixed phrase needs at least two words.")
            node = root
            for form in forms:
                node = node.children.setdefault(form, _Node())
            if node.hit is not None:
                raise ValueError("Duplicate normalised phrase variant.")
            node.hit = (rule, variant)
    return root


def validate_phrases(rules: tuple[PhraseRule, ...] = PHRASES) -> None:
    _index(rules)


def match_phrases(words: tuple[Word, ...], rules: tuple[PhraseRule, ...] = PHRASES) -> tuple[Match, ...]:
    root = _index(rules)
    result = []
    i = 0
    while i < len(words):
        node = root
        best = None
        j = i
        while j < len(words):
            w = words[j]
            if w.form is None or (j > i and (w.gap or not together(words[i], w))):
                break
            child = node.children.get(w.form)
            if child is None:
                break
            node = child
            j += 1
            if node.hit:
                best = (*node.hit, j)
        if best is None:
            i += 1
            continue
        rule, variant, end = best
        result.append(make_match(words, rule.key, rule.category, variant, ((i, end),)))
        i = end
    return tuple(result)
