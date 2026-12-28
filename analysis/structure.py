"""Original-text boundaries and alignment. No language model required."""

import re
from collections.abc import Iterable

from .passage import ListMarker, ProcessedPassage, TextSpan, WordAlignment


_LINE_BREAK = re.compile(r"\r\n|[\r\n]")
_MARKER = re.compile(
    r"(?<![^\r\n])[ \t]*([-*•]|[0-9]+[.)])[ \t]+(?=\S)"
)


def extract_paragraphs(text: str) -> tuple[TextSpan, ...]:
    paragraphs: list[TextSpan] = []
    for match in re.finditer(r"[^\r\n]+", text):
        raw = match.group()
        if not raw.strip():
            continue
        start = match.end() - len(raw.lstrip())
        end = match.start() + len(raw.rstrip())
        if paragraphs:
            gap = text[paragraphs[-1].end:start]
            if len(_LINE_BREAK.findall(gap)) == 1:
                start = paragraphs.pop().start
        paragraphs.append(TextSpan(start, end))
    return tuple(paragraphs)


def find_list_markers(text: str) -> tuple[ListMarker, ...]:
    return tuple(
        ListMarker(
            TextSpan(*m.span(1)),
            "numbered" if m.group(1)[0].isdigit() else "bullet",
            m.end(),
        )
        for m in _MARKER.finditer(text)
    )


def sentence_rules(passage: ProcessedPassage) -> tuple[set[int], set[int]]:
    """Return mandatory and forbidden sentence starts in source characters."""
    required = {p.start for p in passage.paragraphs}
    blocked: set[int] = set()

    # Words include contractions, hyphenated compounds and references.
    for items in (passage.words, passage.numbers, passage.special_numbers):
        for item in items:
            blocked.update(range(item.span.start + 1, item.span.end))

    for marker in passage.list_markers:
        required.add(marker.span.start)
        blocked.update(range(marker.span.start + 1, marker.content_start + 1))

    blocked.difference_update(required)
    return required, blocked


def extract_sentences(
    passage: ProcessedPassage,
    model_starts: Iterable[int],
    required: set[int],
    blocked: set[int],
) -> tuple[TextSpan, ...]:
    """Reconcile model starts with document rules and discard empty fragments."""
    text = passage.original_text
    cuts = {0, len(text), *required}
    for start in model_starts:
        while start < len(text) and text[start].isspace():
            start += 1
        if start not in blocked:
            cuts.add(start)

    marker_starts = {m.span.start for m in passage.list_markers}
    word_starts = [
        w.span.start for w in passage.words if w.span.start not in marker_starts
    ]
    boundaries = sorted(cuts)
    result: list[TextSpan] = []
    i = 0
    for a, b in zip(boundaries, boundaries[1:]):
        while i < len(word_starts) and word_starts[i] < a:
            i += 1
        if i == len(word_starts) or word_starts[i] >= b:
            continue
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            result.append(TextSpan(a, b))
    return tuple(result)


def _links(
    words: tuple[TextSpan, ...],
    spans: tuple[TextSpan, ...],
) -> list[tuple[int, ...]]:
    """Match ordered spans without consuming a token shared by two words."""
    links = []
    i = 0
    for word in words:
        while i < len(spans) and spans[i].end <= word.start:
            i += 1
        j = i
        while j < len(spans) and spans[j].start < word.end:
            j += 1
        links.append(tuple(range(i, j)))
    return links


def align_words(passage: ProcessedPassage) -> tuple[WordAlignment, ...]:
    words = tuple(w.span for w in passage.words)
    tokens = _links(words, tuple(t.span for t in passage.tokens))
    sentences = _links(words, passage.sentences)
    paragraphs = _links(words, passage.paragraphs)

    return tuple(
        WordAlignment(
            i,
            tokens[i],
            sentences[i][0] if sentences[i] else None,
            paragraphs[i][0] if paragraphs[i] else None,
        )
        for i in range(len(words))
    )
