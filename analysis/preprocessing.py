"""Load the English pipeline and convert its output to our passage types."""

from functools import cache

import spacy
from spacy.language import Language
from spacy.tokens import Doc

from .passage import LinguisticToken, TextSpan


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