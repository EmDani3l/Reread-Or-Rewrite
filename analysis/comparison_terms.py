"""Build comparison terms without reparsing or modifying the source passage."""

from dataclasses import replace

from .linguistics import Classification, Component, classify_word
from .normalisation import normalise_content_word, normalise_word
from .passage import ProcessedPassage, WordKind, WrittenWord
from .stopwords import NEGATIONS, POLICY_VERSION, keep_term

_LEMMATISE = frozenset({"NOUN", "VERB", "AUX", "ADJ", "ADV"})


def _content_term(part: Component) -> str | None:
    token = part.token
    pos = token.pos if token else ""
    form = normalise_word(part.text)
    if form in NEGATIONS:
        return form
    if pos == "PROPN":
        return form
    if token and pos in _LEMMATISE:
        lemma = token.lemma.strip()
        if (lemma and lemma.casefold() != "-pron-" and not any(c.isspace() for c in lemma)
                and any(c.isalpha() for c in lemma)):
            form = lemma
    term = normalise_content_word(form)
    return term if keep_term(term, pos) else None


def _terms(info: Classification) -> tuple[str, ...]:
    if info.kind == "protected":
        return (normalise_content_word(info.parts[0].text),)
    if info.kind in {"ambiguous_contraction", "unresolved"}:
        return (normalise_word(info.parts[0].text),)
    return tuple(term for part in info.parts if (term := _content_term(part)))


def build_comparison_terms(passage: ProcessedPassage) -> ProcessedPassage:
    """Consume Phase 3.6A alignments. Keep one result per original written word."""
    if len(passage.alignments) != len(passage.words):
        raise ValueError("Run preprocess_structure before building comparison terms.")

    words: list[WrittenWord] = []
    kinds: list[WordKind] = []
    for index, (word, link) in enumerate(zip(passage.words, passage.alignments, strict=True)):
        if link.word_index != index:
            raise ValueError("Word alignments are out of order.")
        if word.wording is None:
            kinds.append("excluded")
            words.append(word)
            continue
        raw = word.span.extract(passage.original_text)
        tokens = tuple(passage.tokens[i] for i in link.token_indices)
        info = classify_word(raw, word.span.start, tokens)
        kinds.append(info.kind)
        words.append(replace(
            word,
            wording=normalise_word(raw),
            content_terms=_terms(info),
            is_contraction=info.kind in {"contraction", "ambiguous_contraction"},
        ))

    return replace(
        passage, words=tuple(words), word_kinds=tuple(kinds),
        linguistic_version=POLICY_VERSION,
    )
