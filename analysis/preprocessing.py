"""Load the English pipeline and convert its output to our passage types."""

from dataclasses import replace
from functools import cache

import spacy
from spacy.language import Language
from spacy.tokens import Doc

from .comparison_terms import build_comparison_terms
from .failure_context import operation
from .normalisation import normalise_word
from .numerical_preprocessing import preprocess_numbers
from .passage import LinguisticToken, ProcessedPassage, TextSpan, WrittenWord
from .punctuation import classify_punctuation
from .structure import (
    align_words,
    extract_paragraphs,
    extract_sentences,
    sentence_rules,
)
from .words import extract_word_spans


@cache
def get_nlp() -> Language:
    """Reuse one English pipeline across passages in this Python process."""
    # We need grammar and sentence boundaries, but do not use named entities as it is not planned to be used
    return spacy.load("en_core_web_sm", exclude=["ner"])


def parse_text(text: str) -> Doc:
    """Process the original text once, preserving its spacing and case."""
    nlp = get_nlp()
    return nlp(text)


def extract_tokens(doc: Doc) -> tuple[LinguisticToken, ...]:
    """Keep non-space tokens in source order, including punctuation."""
    tokens = []

    for token in doc:
        if token.is_space:
            continue

        start = token.idx
        end = start + len(token.text)
        tokens.append(
            LinguisticToken(
                span=TextSpan(start, end),
                lemma=token.lemma_,
                pos=token.pos_,
                tag=token.tag_,
            )
        )

    return tuple(tokens)

def preprocess_structure(passage: ProcessedPassage) -> ProcessedPassage:
    """Use already extracted words. Reuse Phase 3.5E results when supplied."""
    if passage.numerical_analysis is None:
        passage = preprocess_numbers(passage)

    text = passage.original_text
    passage = replace(passage, paragraphs=extract_paragraphs(text))
    if not text.strip():
        return replace(passage, sentences=(), tokens=(), alignments=())

    required, blocked = sentence_rules(passage)
    with operation("preprocessing", model=True):
        nlp = get_nlp()
    doc = nlp.make_doc(text)
    for token in doc:
        if token.idx in required:
            token.is_sent_start = True
        elif token.idx in blocked:
            token.is_sent_start = False

    # Run the trained components once, using the existing tokenisation.
    doc = nlp(doc)
    sentences = extract_sentences(
        passage, (s.start_char for s in doc.sents), required, blocked
    )
    result = replace(
        passage,
        tokens=extract_tokens(doc),
        sentences=sentences,
        spacy_version=spacy.__version__,
        model_version="en_core_web_sm " + str(nlp.meta["version"]),
    )
    return replace(result, alignments=align_words(result))


def preprocess_linguistics(passage: ProcessedPassage) -> ProcessedPassage:
    """Reuse a structured passage or complete the preceding steps once."""
    structured = bool(passage.alignments) or (
        not passage.words and (passage.spacy_version or passage.linguistic_version)
    )
    if not structured:
        passage = preprocess_structure(passage)
    return build_comparison_terms(passage)


def prepare_passage(text: str) -> ProcessedPassage:
    """Prepare one original text. Run validation separately at the run boundary."""
    words = tuple(
        WrittenWord(span, normalise_word(span.extract(text)), ())
        for span in extract_word_spans(text)
    )
    passage = preprocess_linguistics(ProcessedPassage(text, words))
    return classify_punctuation(passage)
