"""Shared original-word boundaries and source evidence for predefined matches."""

import re
from dataclasses import dataclass

from .linguistic_statistics import GrammarStatistics
from .normalisation import normalise_word
from .passage import ProcessedPassage, TextSpan
from .words import extract_word_spans


@dataclass(frozen=True, slots=True)
class Word:
    span: TextSpan
    form: str | None
    sentence: int
    paragraph: int
    item: int
    initial: bool
    gap: str
    number: bool
    adjective: bool

    @property
    def variable(self) -> bool:
        return self.form is not None or self.number


@dataclass(frozen=True, slots=True)
class Match:
    key: str
    category: str
    variant: str
    span: TextSpan
    anchors: tuple[TextSpan, ...]
    sections: tuple[TextSpan, ...]
    word_indices: tuple[int, ...]
    sentence_indices: tuple[int, ...]
    paragraph_index: int
    sentence_opening: bool


def literal(text: str) -> tuple[str, ...]:
    """Validate a catalogue literal with the same word boundaries used for input."""
    spans = extract_word_spans(text)
    if not spans or " ".join(s.extract(text) for s in spans) != text:
        raise ValueError("Expected words separated by single spaces in a literal.")
    return tuple(normalise_word(s.extract(text)) for s in spans)


def validate_header(key: str, category: str, label: str, keys: set[str]) -> None:
    if (key in keys or not re.fullmatch("[a-z][a-z0-9_]*", key)
            or not re.fullmatch("[a-z][a-z0-9_]*", category) or not label.strip()):
        raise ValueError("Invalid or duplicate catalogue identifier, category or label.")
    keys.add(key)


def prepare_words(p: ProcessedPassage, grammar: GrammarStatistics,
                  references: tuple[int, ...], numerical: tuple[int, ...]) -> tuple[Word, ...]:
    """Keep excluded positions in the stream so unrelated neighbours never join."""
    refs, numbers = set(references), set(numerical)
    adjectives = {i for t in grammar.parts.tokens if t.exclusion is None and t.pos == "ADJ"
                  for i in t.word_indices}
    # Punctuation inside an accepted numerical expression belongs to the slot.
    special = iter(p.special_numbers)
    expression = next(special, None)
    markers = p.list_markers
    marker = 0
    previous: tuple[int, int, int] | None = None
    end = 0
    words: list[Word] = []
    for i, (w, link) in enumerate(zip(p.words, p.alignments, strict=True)):
        while marker < len(markers) and markers[marker].span.end <= w.span.start:
            marker += 1
        structural = marker < len(markers) and markers[marker].span.start < w.span.end
        sent = link.sentence_index if link.sentence_index is not None else -1
        para = link.paragraph_index if link.paragraph_index is not None else -1
        location = (sent, para, marker)
        blocked = structural or i in refs or min(sent, para) < 0
        number = not blocked and i in numbers
        form = None if blocked or number else w.wording
        gap = p.original_text[end:w.span.start]
        # Empty string denotes actual whitespace. Touching word spans are not a space.
        separator = gap.strip() if gap else "<joined>"
        while expression is not None and expression.span.end <= w.span.start:
            expression = next(special, None)
        if (separator and number and i > 0 and words[-1].number and expression is not None
                and expression.span.start <= words[-1].span.start
                and w.span.end <= expression.span.end):
            separator = ""
        words.append(Word(w.span, form, sent, para, marker, not structural and previous != location,
                          separator, number, i in adjectives))
        if not structural:
            previous = location
        end = w.span.end
    return tuple(words)


def together(a: Word, b: Word) -> bool:
    return a.item == b.item and a.paragraph == b.paragraph and a.sentence == b.sentence


def accepts(words: tuple[Word, ...], i: int, anchor: tuple[str, ...]) -> bool:
    if i + len(anchor) > len(words):
        return False
    for j, form in enumerate(anchor, i):
        w = words[j]
        if w.form != form or (j > i and (w.gap or not together(words[i], w))):
            return False
    return True


def make_match(words: tuple[Word, ...], key: str, category: str, variant: str,
               anchors: tuple[tuple[int, int], ...],
               sections: tuple[tuple[int, int], ...] = ()) -> Match:
    """All ranges are half-open. Never duplicate the passage in a result."""
    def span(a: int, b: int) -> TextSpan:
        return TextSpan(words[a].span.start, words[b-1].span.end)

    start = anchors[0][0]
    end = sections[-1][1] if sections else anchors[-1][1]
    first, last = words[start], words[end-1]
    return Match(key, category, variant, span(start, end),
                 tuple(span(*pair) for pair in anchors),
                 tuple(span(*pair) for pair in sections),
                 tuple(range(start, end)), tuple(range(first.sentence, last.sentence + 1)),
                 first.paragraph, first.initial)
