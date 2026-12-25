"""Comparison forms and spelling counts for words from the original passage."""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from unicodedata import normalize

from .references import find_references
from .words import DOTTED_INITIALS, MATH_EXPRESSION, extract_word_spans


# NFC does not make typographic apostrophes or hyphens identical.
_PUNCTUATION = str.maketrans({
    "’": "'", "‘": "'", "ʼ": "'",
    "‐": "-", "‑": "-",
})

# Exact spellings only. The right-hand form is the shared content key.
# These labels describe the spelling used here, not a writer's nationality.
BRITISH_TO_AMERICAN = {
    "colour": "color",
    "colours": "colors",
    "coloured": "colored",
    "behaviour": "behavior",
    "behaviours": "behaviors",
    "behavioural": "behavioral",
    "favour": "favor",
    "favourite": "favorite",
    "favourites": "favorites",
    "honour": "honor",
    "labour": "labor",
    "neighbour": "neighbor",
    "neighbours": "neighbors",
    "centre": "center",
    "centres": "centers",
    "centred": "centered",
    "theatre": "theater",
    "defence": "defense",
    "offence": "offense",
    "analyse": "analyze",
    "analysed": "analyzed",
    "analysing": "analyzing",
    "normalise": "normalize",
    "normalised": "normalized",
    "normalisation": "normalization",
    "organisation": "organization",
    "organisations": "organizations",
    "organise": "organize",
    "organised": "organized",
    "recognise": "recognize",
    "recognised": "recognized",
    "optimisation": "optimization",
    "optimise": "optimize",
    "travelling": "traveling",
    "travelled": "traveled",
    "modelling": "modeling",
    "modelled": "modeled",
    "labelled": "labeled",
    "labelling": "labeling",
    "cancelled": "canceled",
}
_AMERICAN_FORMS = frozenset(BRITISH_TO_AMERICAN.values())


def normalise_word(word: str) -> str:
    """Return the wording form for one extracted word. Preserve math case."""
    word = normalize("NFC", word)
    if re.fullmatch(MATH_EXPRESSION, word):
        return word

    # Case folding can introduce combining characters, so finish in NFC.
    return normalize("NFC", word.translate(_PUNCTUATION).casefold())


def normalise_content_word(word: str) -> str:
    """Return one content form before contraction, compound and stop-word rules."""
    wording = normalise_word(word)
    if re.fullmatch(DOTTED_INITIALS, wording):
        return wording.replace(".", "")
    return BRITISH_TO_AMERICAN.get(wording, wording)


@dataclass
class SpellingSummary:
    """Counts of recognised written forms in a single passage."""

    british: Counter[str]
    american: Counter[str]

    @property
    def british_count(self) -> int:
        return self.british.total()

    @property
    def american_count(self) -> int:
        return self.american.total()

    @property
    def distinct_variants(self) -> int:
        """Count 'colour color colour' as two distinct spellings."""
        return len(self.british) + len(self.american)

    @property
    def mixed_pairs(self) -> tuple[tuple[str, str], ...]:
        """List pairs for which both spellings occur in this passage."""
        return tuple(
            (uk, us) for uk, us in BRITISH_TO_AMERICAN.items()
            if uk in self.british and us in self.american
        )


def spelling_summary(text: str) -> SpellingSummary:
    """Count exact wording forms before mapping them to shared content keys."""
    refs = find_references(text)
    excluded = set(refs.urls + refs.emails)
    british: Counter[str] = Counter()
    american: Counter[str] = Counter()

    for span in extract_word_spans(text, refs):
        if span in excluded:
            continue
        word = normalise_word(span.extract(text))
        if word in BRITISH_TO_AMERICAN:
            british[word] += 1
        elif word in _AMERICAN_FORMS:
            american[word] += 1

    return SpellingSummary(british, american)


def compare_spellings(texts: Sequence[str]) -> tuple[SpellingSummary, ...]:
    """Return one summary per input, in order. Validate run limits separately."""
    if isinstance(texts, str):
        raise TypeError("Use spelling_summary(text) for a single passage.")
    return tuple(spelling_summary(text) for text in texts)