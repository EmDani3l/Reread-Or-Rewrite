"""Optional diagnostics for completed passages. No model or database access."""

from collections.abc import Iterable

from .passage import ProcessedPassage, TextSpan
from .structure import align_words
from .version import PreprocessingVersions


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _ordered(spans: Iterable[TextSpan], size: int, name: str) -> None:
    cursor = 0
    for span in spans:
        _require(cursor <= span.start < span.end <= size, f"Invalid {name} span or order.")
        cursor = span.end


def _check_numbers(p: ProcessedPassage, size: int) -> None:
    spans = sorted(
        (item.span for item in (*p.numbers, *p.special_numbers)),
        key=lambda span: span.start,
    )
    _ordered(spans, size, "numerical")
    for item in p.special_numbers:
        for part in item.excluded_spans:
            _require(item.span.start <= part.start < part.end <= item.span.end,
                     "Numerical exclusion outside its expression.")
    if p.numerical_analysis is None:
        raise ValueError("Missing numerical analysis.")
    accepted = [item.span for item in p.numerical_analysis.expressions]
    _require(accepted == spans, "Numerical analysis and stored expressions disagree.")


def _check_punctuation(p: ProcessedPassage, size: int) -> None:
    _ordered((m.span for m in p.punctuation), size, "punctuation")
    marks = {m.span: m.role for m in p.punctuation}
    _require(all(s.end == s.start + 1 for s in marks), "Expected a single character per mark.")
    _ordered((s.span for s in p.punctuation_sequences), size, "sequence")
    for seq in p.punctuation_sequences:
        _require(all(TextSpan(i, i + 1) in marks for i in range(seq.span.start, seq.span.end)),
                 "Punctuation sequence refers to missing marks.")

    used: set[TextSpan] = set()
    for pair in p.punctuation_pairs:
        _require(pair.depth >= 1 and (pair.opening is not None or pair.closing is not None),
                 "Invalid punctuation pair.")
        if pair.opening is not None and pair.closing is not None:
            _require(pair.opening.end <= pair.closing.start, "Reversed punctuation pair.")
        for endpoint, side in ((pair.opening, "open"), (pair.closing, "close")):
            if endpoint is not None:
                _require(endpoint not in used and marks.get(endpoint) in
                         {side + "_bracket", side + "_quote"}, "Invalid punctuation endpoint.")
                used.add(endpoint)
    delimiters = {s for s, role in marks.items()
                  if role in {"open_bracket", "close_bracket", "open_quote", "close_quote"}}
    _require(used == delimiters, "Missing punctuation pair records.")


def check_consistency(passage: ProcessedPassage, original: str) -> None:
    """Raise ValueError at the first broken invariant, without quoting user text."""
    p = passage
    _require(p.original_text == original, "Original text changed.")
    PreprocessingVersions.from_passage(p)
    size = len(original)
    _ordered((w.span for w in p.words), size, "word")
    _ordered((t.span for t in p.tokens), size, "token")
    _ordered(p.sentences, size, "sentence")
    _ordered(p.paragraphs, size, "paragraph")
    _ordered((m.span for m in p.list_markers), size, "list marker")
    for marker in p.list_markers:
        _require(marker.span.end <= marker.content_start < size, "Invalid list content start.")

    paragraph = 0
    for sentence in p.sentences:
        while paragraph < len(p.paragraphs) and p.paragraphs[paragraph].end <= sentence.start:
            paragraph += 1
        _require(paragraph < len(p.paragraphs)
                 and p.paragraphs[paragraph].start <= sentence.start
                 and sentence.end <= p.paragraphs[paragraph].end,
                 "Sentence outside a paragraph.")

    _require(len(p.words) == len(p.word_kinds) == len(p.alignments),
             "Each word needs a classification and an alignment.")
    _require(p.alignments == align_words(p), "Invalid word, token, sentence or paragraph index.")
    for word, kind in zip(p.words, p.word_kinds, strict=True):
        _require((word.wording is None) == (kind == "excluded"), "Word exclusion mismatch.")
        _require(word.wording is not None or not word.content_terms,
                 "An excluded word contributed content terms.")

    _check_numbers(p, size)
    _check_punctuation(p, size)
