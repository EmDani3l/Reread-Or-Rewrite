"""Part-of-speech statistics from existing, source-aligned English tokens."""

from collections import defaultdict
from dataclasses import dataclass

from .measures import percentage
from .normalisation import normalise_word
from .occurrences import OccurrenceTable, occurrence_table
from .passage import ProcessedPassage, TextSpan

LEXICAL = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV"})
FUNCTION = frozenset({"AUX", "PRON", "DET", "ADP", "CCONJ", "SCONJ", "PART"})
ELIGIBLE = tuple(sorted(LEXICAL | FUNCTION | {"INTJ", "NUM"}))
_DEGREES = {"JJ": "base", "JJR": "comparative", "JJS": "superlative",
            "RB": "base", "RBR": "comparative", "RBS": "superlative", "WRB": "wh"}
_NOUN_NUMBER = {"NN": "singular", "NNS": "plural", "NNP": "singular", "NNPS": "plural"}


@dataclass(frozen=True, slots=True)
class GrammaticalToken:
    token_index: int
    span: TextSpan
    word_indices: tuple[int, ...]
    sentence_index: int | None
    form: str
    lemma: str
    pos: str
    tag: str
    exclusion: str | None


@dataclass(frozen=True)
class CategoryStatistics:
    pos: str
    forms: OccurrenceTable
    lemmas: OccurrenceTable
    tags: OccurrenceTable
    degree: OccurrenceTable
    number: OccurrenceTable

    @property
    def total(self) -> int:
        return self.forms.total

    @property
    def distinct_forms(self) -> int:
        return len(self.forms.rows)

    @property
    def distinct_lemmas(self) -> int:
        return len(self.lemmas.rows)

    @property
    def repeated_form_occurrences(self) -> int:
        """Occurrences beyond each form's first use."""
        return self.total - self.distinct_forms

    @property
    def repeated_lemma_occurrences(self) -> int:
        return self.total - self.distinct_lemmas


@dataclass(frozen=True)
class PartsOfSpeech:
    tokens: tuple[GrammaticalToken, ...]
    raw_pos: OccurrenceTable
    excluded: OccurrenceTable
    pos: OccurrenceTable
    categories: tuple[CategoryStatistics, ...]
    ly_adverbs: OccurrenceTable

    def category(self, pos: str) -> CategoryStatistics:
        for item in self.categories:
            if item.pos == pos:
                return item
        raise KeyError(pos)

    @property
    def ly_percentage(self) -> float | None:
        return percentage(self.ly_adverbs.total, self.pos.count("ADV"))


def _overlaps(p: ProcessedPassage, spans: tuple[TextSpan, ...]) -> set[int]:
    """Both inputs are in source order. A token can span several words."""
    indices: set[int] = set()
    j = 0
    for i, token in enumerate(p.tokens):
        while j < len(spans) and spans[j].end <= token.span.start:
            j += 1
        if j == len(spans):
            break
        if spans[j].start < token.span.end:
            indices.add(i)
    return indices


def annotated_tokens(
    p: ProcessedPassage, reference_indices: tuple[int, ...]
) -> tuple[GrammaticalToken, ...]:
    """Reverse word alignments once. Iterate the stored tokens in source order."""
    links: dict[int, list[int]] = defaultdict(list)
    for link in p.alignments:
        for index in link.token_indices:
            if not 0 <= index < len(p.tokens):
                raise ValueError("Invalid grammatical token index.")
            links[index].append(link.word_index)

    markers = _overlaps(p, tuple(m.span for m in p.list_markers))
    addresses = _overlaps(p, tuple(p.words[i].span for i in reference_indices))
    numbers = _overlaps(p, p.numerical_word_spans)
    items = []
    sentence = 0
    for i, token in enumerate(p.tokens):
        span = token.span
        raw = span.extract(p.original_text)
        pos = token.pos or "X"
        form = normalise_word(raw)
        lemma = token.lemma.strip()
        if not lemma or lemma.casefold() == "-pron-":
            lemma = form
        else:
            lemma = normalise_word(lemma)
        while sentence < len(p.sentences) and p.sentences[sentence].end <= span.start:
            sentence += 1
        assigned = None
        if sentence < len(p.sentences) and p.sentences[sentence].start <= span.start:
            assigned = sentence

        reason = None
        if i in markers:
            reason = "list_marker"
        elif i in addresses:
            reason = "reference"
        elif i in numbers:
            reason = "numerical"
        elif pos == "SPACE" or raw.isspace():
            reason = "space"
        elif pos == "PUNCT":
            reason = "punctuation"
        elif pos == "SYM" or (not any(c.isalnum() for c in raw) and token.tag != "POS"):
            reason = "symbol"
        elif pos not in ELIGIBLE:
            reason = "unknown"
        items.append(GrammaticalToken(i, span, tuple(links.get(i, ())), assigned, form,
                                      lemma, pos, token.tag or "unknown", reason))
    return tuple(items)


def subtype(pos: str, tag: str) -> str:
    """Interpret detailed tags only within their grammatical category."""
    if pos == "ADJ" and tag.startswith("JJ"):
        return _DEGREES.get(tag, "other")
    if pos == "ADV" and (tag.startswith("RB") or tag == "WRB"):
        return _DEGREES.get(tag, "other")
    if pos in {"NOUN", "PROPN"}:
        return _NOUN_NUMBER.get(tag, "other")
    return "other"


def _category(pos: str, tokens: list[GrammaticalToken], n: int) -> CategoryStatistics:
    degrees = []
    numbers = []
    if pos in {"ADJ", "ADV"}:
        degrees = [(subtype(pos, t.tag), t.span) for t in tokens]
    if pos in {"NOUN", "PROPN"}:
        numbers = [(subtype(pos, t.tag), t.span) for t in tokens]
    return CategoryStatistics(
        pos,
        occurrence_table(((t.form, t.span) for t in tokens), n),
        occurrence_table(((t.lemma, t.span) for t in tokens), n),
        occurrence_table(((t.tag, t.span) for t in tokens), n),
        occurrence_table(degrees, n),
        occurrence_table(numbers, n),
    )


def calculate_parts(p: ProcessedPassage, reference_indices: tuple[int, ...]) -> PartsOfSpeech:
    tokens = annotated_tokens(p, reference_indices)
    n = p.word_count
    by_pos: dict[str, list[GrammaticalToken]] = defaultdict(list)
    excluded = []
    included = []
    for t in tokens:
        if t.exclusion is None:
            included.append((t.pos, t.span))
            by_pos[t.pos].append(t)
        else:
            excluded.append((t.exclusion, t.span))
    return PartsOfSpeech(
        tokens=tokens,
        raw_pos=occurrence_table(((t.pos, t.span) for t in tokens), n),
        excluded=occurrence_table(excluded, n),
        pos=occurrence_table(included, n),
        categories=tuple(_category(pos, by_pos[pos], n) for pos in ELIGIBLE),
        ly_adverbs=occurrence_table(((t.form, t.span) for t in by_pos["ADV"]
                                     if t.form.endswith("ly")), n),
    )
