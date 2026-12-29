"""Bounded grammatical templates over the same written words as fixed phrases."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from .pattern_definitions import MAX_WORDS, PATTERNS, PatternRule
from .phrase_matching import Match, Word, accepts, literal, make_match, together, validate_header

_ALLOWED = {"", ",", ";", ":", "—", "–", "--", "."}


@dataclass(frozen=True)
class _Compiled:
    rule: PatternRule
    opening: tuple[str, ...]
    pivots: tuple[tuple[str, ...], ...]


@lru_cache(maxsize=8)
def _index(rules: tuple[PatternRule, ...]) -> dict[str, list[_Compiled]]:
    index: dict[str, list[_Compiled]] = defaultdict(list)
    keys: set[str] = set()
    used = set()
    for r in rules:
        validate_header(r.key, r.category, r.label, keys)
        if (not r.openings or r.mode not in {"pair", "clause", "degree"}
                or (r.mode == "pair") != bool(r.pivots)
                or any(type(v) is not int or not 1 <= v <= 20 for v in (r.gap, r.tail))
                or not r.separators or not set(r.separators) <= _ALLOWED
                or (r.mode == "clause" and "" in r.separators)
                or (r.mode == "degree" and r.tail != 1)
                or r.adjacent != ("." in r.separators)
                or (r.adjacent and r.mode != "pair")):
            raise ValueError("Invalid pattern anchors, mode, boundary or limits.")
        pivots = tuple(sorted((literal(v) for v in r.pivots), key=len, reverse=True))
        for raw in r.openings:
            opening = literal(raw)
            for pivot in pivots or ((),):
                signature = (r.mode, opening, pivot)
                if signature in used:
                    raise ValueError("Duplicate normalised pattern anchors.")
                if len(opening) + len(pivot) + (1 if r.mode == "degree" else 2) > MAX_WORDS:
                    raise ValueError("Pattern cannot fit within the word limit.")
                used.add(signature)
            index[opening[0]].append(_Compiled(r, opening, pivots))
    return dict(index)


def validate_patterns(rules: tuple[PatternRule, ...] = PATTERNS) -> None:
    _index(rules)


def _separator(left: Word, right: Word, rule: PatternRule) -> bool:
    if left.paragraph != right.paragraph or left.item != right.item:
        return False
    if right.gap not in rule.separators:
        return False
    if left.sentence == right.sentence:
        return True
    return (rule.adjacent and right.gap == "." and right.initial
            and right.sentence == left.sentence + 1)


def _tail(words: tuple[Word, ...], start: int, limit: int) -> int | None:
    """Include the final clause until punctuation or a boundary. Never truncate to fit."""
    end = start
    while end < len(words):
        w = words[end]
        if not together(words[start], w) or (end > start and w.gap):
            break
        if not w.variable or end - start >= limit:
            return None
        end += 1
    return end if end > start else None


def _candidate(words: tuple[Word, ...], i: int, c: _Compiled) -> Match | None:
    r = c.rule
    if (r.initial and not words[i].initial) or not accepts(words, i, c.opening):
        return None
    x = i + len(c.opening)
    if x >= len(words) or words[x].gap or not together(words[i], words[x]):
        return None
    opening = " ".join(c.opening)
    if r.mode == "degree":
        if words[x].form is not None and words[x].adjective:
            return make_match(words, r.key, r.category, opening, ((i, x),), ((x, x+1),))
        return None

    # Do not rescue an incomplete "not only" or "not just" as generic "not X but Y".
    if r.key == "not_but" and words[x].form in {"only", "just"}:
        return None

    for j in range(x, min(len(words), x + r.gap + 1)):
        w = words[j]
        if not w.variable:
            return None
        if _separator(words[j-1], w, r):
            if r.mode == "clause":
                pivot = ()
            else:
                match = next((a for a in c.pivots if accepts(words, j, a)), None)
                if match is None:
                    # A punctuation boundary cannot be crossed in search of a later pivot.
                    if w.gap:
                        return None
                    continue
                pivot = match
            if j == x:
                return None
            y = j + len(pivot)
            if y >= len(words) or (pivot and (words[y].gap or not together(w, words[y]))):
                return None
            end = _tail(words, y, r.tail)
            if end is None or end - i > MAX_WORDS:
                return None
            # The generic frame must not swallow an empty slot in its more specific form.
            if r.key == "not_its" and words[x].form == words[y].form == "about":
                return None
            anchors = ((i, x), (j, y)) if pivot else ((i, x),)
            variant = opening + (" … " + " ".join(pivot) if pivot else "")
            return make_match(words, r.key, r.category, variant, anchors, ((x, j), (y, end)))
        if w.gap or not together(words[i], w):
            return None
    return None


def match_patterns(words: tuple[Word, ...],
                   rules: tuple[PatternRule, ...] = PATTERNS) -> tuple[Match, ...]:
    """Compete on shared anchors. Independent structures may share a variable."""
    index = _index(rules)
    candidates = []
    for i, word in enumerate(words):
        if word.form is None:
            continue
        for spec in index.get(word.form, ()):
            hit = _candidate(words, i, spec)
            if hit is not None:
                specificity = sum(a.end - a.start for a in hit.anchors)
                candidates.append((-spec.rule.priority, -specificity, i, hit.key, hit))
    chosen = []
    claimed: set[int] = set()
    for _, _, _, _, hit in sorted(candidates, key=lambda row: row[:4]):
        positions = {idx for idx in hit.word_indices for a in hit.anchors
                     if a.start <= words[idx].span.start < a.end}
        if positions.isdisjoint(claimed):
            claimed.update(positions)
            chosen.append(hit)
    return tuple(sorted(chosen, key=lambda h: (h.span.start, h.span.end, h.key)))
