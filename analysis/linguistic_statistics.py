"""Passage and sentence summaries over the Phase 5A grammatical token stream."""

from dataclasses import dataclass

from .grammar import (
    ELIGIBLE, FUNCTION, LEXICAL, CategoryStatistics, GrammaticalToken, PartsOfSpeech, calculate_parts,
)
from .measures import DistributionStatistics, distribution, percentage
from .normalisation import normalise_word
from .occurrences import OccurrenceTable, occurrence_table
from .passage import ProcessedPassage, TextSpan
from .word_groups import WordGroupStatistics, calculate_groups


@dataclass(frozen=True)
class GrammaticalComposition:
    classes: OccurrenceTable
    noun_count: int
    verb_count: int
    adjective_count: int
    adverb_count: int

    @property
    def lexical_density(self) -> float | None:
        return self.classes.share("lexical")

    @property
    def function_percentage(self) -> float | None:
        return self.classes.share("function")

    @property
    def noun_percentage(self) -> float | None:
        return percentage(self.noun_count, self.classes.total)

    @property
    def noun_to_verb(self) -> float | None:
        return self.noun_count / self.verb_count if self.verb_count else None

    @property
    def adjective_to_noun(self) -> float | None:
        return self.adjective_count / self.noun_count if self.noun_count else None

    @property
    def adverb_to_verb(self) -> float | None:
        return self.adverb_count / self.verb_count if self.verb_count else None


@dataclass(frozen=True)
class SentenceCategory:
    pos: str
    counts: DistributionStatistics
    unassigned: int

    @property
    def without_count(self) -> int:
        return dict(self.counts.frequencies).get(0, 0)

    @property
    def with_count(self) -> int:
        return self.counts.count - self.without_count

    @property
    def with_percentage(self) -> float | None:
        return percentage(self.with_count, self.counts.count)

    @property
    def without_percentage(self) -> float | None:
        return percentage(self.without_count, self.counts.count)


@dataclass(frozen=True)
class SentenceGrammar:
    categories: tuple[SentenceCategory, ...]
    opening_pos: OccurrenceTable
    opening_words: OccurrenceTable

    def category(self, pos: str) -> SentenceCategory:
        for item in self.categories:
            if item.pos == pos:
                return item
        raise KeyError(pos)


@dataclass(frozen=True)
class GrammarStatistics:
    parts: PartsOfSpeech
    groups: WordGroupStatistics
    composition: GrammaticalComposition
    sentences: SentenceGrammar

    @property
    def adjectives(self) -> CategoryStatistics:
        return self.parts.category("ADJ")


def _class(pos: str) -> str:
    if pos in LEXICAL:
        return "lexical"
    if pos in FUNCTION:
        return "function"
    return "other"


def _opening(p: ProcessedPassage, token: GrammaticalToken) -> tuple[str, str, TextSpan]:
    # Highlight the complete written word even when the model split a contraction.
    span = p.words[token.word_indices[0]].span if token.word_indices else token.span
    label = "NUM" if token.exclusion == "numerical" else token.pos
    word = span.extract(p.original_text)
    return label, normalise_word(word), span


def calculate_grammar(
    p: ProcessedPassage, reference_indices: tuple[int, ...]
) -> GrammarStatistics:
    """Aggregate one passage. Preserve all recognised sentences, including zeros."""
    parts = calculate_parts(p, reference_indices)
    count = parts.pos.count
    n = p.word_count
    classes = []
    per_sentence = {key: [0] * len(p.sentences) for key in ELIGIBLE}
    unassigned = dict.fromkeys(ELIGIBLE, 0)
    first: dict[int, GrammaticalToken] = {}
    for t in parts.tokens:
        i = t.sentence_index
        if i is not None and t.exclusion in {None, "numerical"}:
            first.setdefault(i, t)
        if t.exclusion is not None:
            continue
        classes.append((_class(t.pos), t.span))
        if i is None:
            unassigned[t.pos] += 1
        else:
            per_sentence[t.pos][i] += 1

    opening_pos = []
    opening_words = []
    for i, sentence in enumerate(p.sentences):
        if i not in first:
            opening_pos.append(("none", sentence))
            continue
        pos, word, span = _opening(p, first[i])
        opening_pos.append((pos, span))
        opening_words.append((word, span))
    return GrammarStatistics(
        parts=parts,
        groups=calculate_groups(p, parts),
        composition=GrammaticalComposition(
            occurrence_table(classes, n), count("NOUN") + count("PROPN"),
            count("VERB"), count("ADJ"), count("ADV"),
        ),
        sentences=SentenceGrammar(
            categories=tuple(SentenceCategory(pos, distribution(values), unassigned[pos])
                             for pos, values in per_sentence.items()),
            opening_pos=occurrence_table(opening_pos, n),
            opening_words=occurrence_table(opening_words, n),
        ),
    )
