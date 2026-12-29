"""Deterministic sentence cuts and annotations for Phase 5B unit tests."""

from dataclasses import replace

from analysis.comparison_terms import build_comparison_terms
from analysis.descriptive import calculate_passage_statistics
from analysis.passage import LinguisticToken, NumberExpression, ProcessedPassage, TextSpan, WrittenWord
from analysis.phrase_matching import prepare_words
from analysis.punctuation import classify_punctuation
from analysis.references import exclude_references, find_references
from analysis.structure import align_words, extract_paragraphs, find_list_markers
from analysis.words import extract_word_spans


def prepared(*sentences: str, numbers: tuple[str, ...] = (), adjectives: tuple[str, ...] = ()):
    text = " ".join(sentences)
    boundaries = []
    cursor = 0
    for sentence in sentences:
        if sentence.strip():
            boundaries.append(TextSpan(cursor + len(sentence) - len(sentence.lstrip()),
                                       cursor + len(sentence.rstrip())))
        cursor += len(sentence) + 1
    marked = []
    cursor = 0
    for raw in numbers:
        start = text.index(raw, cursor)
        cursor = start + len(raw)
        marked.append(NumberExpression(TextSpan(start, cursor), "digits"))

    words = []
    tokens = []
    for span in extract_word_spans(text):
        raw = span.extract(text)
        excluded = any(x.span.start <= span.start < x.span.end for x in marked)
        words.append(WrittenWord(span, None if excluded else raw, ()))
        if raw in adjectives:
            tokens.append(LinguisticToken(span, raw, "ADJ", "JJ"))
    p = ProcessedPassage(text, tuple(words), sentences=tuple(boundaries),
                         paragraphs=extract_paragraphs(text), list_markers=find_list_markers(text),
                         tokens=tuple(tokens), numbers=tuple(marked))
    p = exclude_references(p, find_references(text))
    p = build_comparison_terms(replace(p, alignments=align_words(p)))
    return classify_punctuation(p)


def summary(*sentences: str, **kwargs):
    return calculate_passage_statistics(prepared(*sentences, **kwargs), check=True).phrases


def stream(*sentences: str, **kwargs):
    p = prepared(*sentences, **kwargs)
    s = calculate_passage_statistics(p)
    return prepare_words(p, s.grammar, s.lengths.reference_word_indices, s.numerical.numerical_word_indices)
