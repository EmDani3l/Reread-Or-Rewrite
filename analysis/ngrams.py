"""Contiguous windows of original written words in two aligned views."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

from .normalisation import BRITISH_TO_AMERICAN, normalise_word
from .passage import ProcessedPassage, TextSpan
from .phrase_matching import Word, together

Key = tuple[str, ...]
View = Literal["wording", "normalised"]


@dataclass(frozen=True)
class DiscoveryConfig:
    min_n: int = 2
    max_n: int = 5

    def __post_init__(self) -> None:
        if (type(self.min_n) is not int or type(self.max_n) is not int
                or not 2 <= self.min_n <= self.max_n <= 10):
            raise ValueError("Expected integer phrase lengths 2 <= min_n <= max_n <= 10.")

    @property
    def lengths(self) -> range:
        return range(self.min_n, self.max_n + 1)

    def index(self, n: int, view: View) -> int:
        if view not in ("wording", "normalised") or type(n) is not int or n not in self.lengths:
            raise ValueError("Unknown view or phrase length outside the configured range.")
        return n - self.min_n


@dataclass(frozen=True, slots=True)
class Segment:
    start: int
    wording: Key
    normalised: Key


@dataclass(frozen=True, slots=True)
class Source:
    text: str = field(repr=False)
    words: tuple[Word, ...] = field(repr=False)
    content: tuple[bool, ...]
    sentence_count: int
    segments: tuple[Segment, ...]

    def span(self, start: int, n: int) -> TextSpan:
        return TextSpan(self.words[start].span.start, self.words[start + n - 1].span.end)

    def windows(self, n: int, view: View) -> Iterator[tuple[Key, int]]:
        for segment in self.segments:
            keys = segment.wording if view == "wording" else segment.normalised
            for offset in range(len(keys) - n + 1):
                yield keys[offset:offset + n], segment.start + offset


def _normalised(p: ProcessedPassage, i: int, form: str) -> str:
    if p.word_kinds and p.word_kinds[i] != "ordinary":
        return form
    aligned = p.alignments[i].token_indices
    if len(aligned) == 1 and p.word_kinds:
        token = p.tokens[aligned[0]]
        lemma = token.lemma.strip()
        if (token.span == p.words[i].span and token.pos in {"NOUN", "VERB", "AUX", "ADV", "ADJ"}
                and lemma.isalpha()):
            form = normalise_word(lemma)
    return BRITISH_TO_AMERICAN.get(form, form)


def make_source(p: ProcessedPassage, words: tuple[Word, ...]) -> Source:
    """A barrier ends the segment even when the barrier itself contributes no key."""
    segments = []
    raw: list[str] = []
    normal: list[str] = []

    def flush(end: int) -> None:
        if raw:
            keys = tuple(raw)
            segments.append(Segment(end - len(raw), keys, keys if raw == normal else tuple(normal)))
            raw.clear()
            normal.clear()

    for i, word in enumerate(words):
        if word.form is None or word.gap or (raw and not together(words[i - 1], word)):
            flush(i)
        if word.form is not None:
            raw.append(word.form)
            normal.append(_normalised(p, i, word.form))
    flush(len(words))
    return Source(p.original_text, words, tuple(bool(w.content_terms) for w in p.words),
                  len(p.sentences), tuple(segments))
