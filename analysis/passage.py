"""Data shared by the text analysis functions. No Django or spaCy imports."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .numerical_preprocessing import NumericalAnalysis

@dataclass(frozen=True)
class TextSpan:
    """A range in the original Python string. The end position is excluded."""

    start: int
    end: int

    def extract(self, text: str) -> str:
        if not 0 <= self.start < self.end <= len(text):
            raise ValueError("The span must cover part of the original text.")
        return text[self.start:self.end]


@dataclass(frozen=True)
class WrittenWord:
    """One written word, including words that belong to a number expression."""

    span: TextSpan
    # None excludes this word from both views and breaks an exact phrase.
    wording: str | None
    # A stop word may contribute no terms. A compound may contribute several.
    content_terms: tuple[str, ...]
    is_contraction: bool = False

    def __post_init__(self) -> None:
        if self.wording is None and self.content_terms:
            raise ValueError("An excluded word cannot contribute content terms.")


@dataclass(frozen=True)
class NumberExpression:
    """One number may cover several written words, e.g. 'forty three'."""

    span: TextSpan
    form: Literal["digits", "spelled_out", "mixed"]
    kind: Literal["integer", "decimal", "percentage", "currency"] = "integer"


@dataclass(frozen=True)
class SpecialNumberExpression:
    """A complete special format and the portions excluded from comparisons."""

    span: TextSpan
    kind: Literal["date", "time", "fraction", "range", "ratio", "ambiguous"]
    format_type: str
    excluded_spans: tuple[TextSpan, ...]

    def __post_init__(self) -> None:
        if not 0 <= self.span.start < self.span.end:
            raise ValueError("The expression must have a valid, non-empty span.")
        if not self.excluded_spans:
            raise ValueError("Provide at least one excluded span.")

        previous_end = self.span.start
        for part in self.excluded_spans:
            if not previous_end <= part.start < part.end <= self.span.end:
                raise ValueError(
                    "Excluded spans must be non-empty, ordered, non-overlapping "
                    "and inside the expression."
                )
            previous_end = part.end


@dataclass(frozen=True)
class LinguisticToken:
    """Grammatical information for one token from the language model."""

    span: TextSpan
    lemma: str
    pos: str
    tag: str


WordKind = Literal[
    "ordinary", "protected", "compound", "possessive", "contraction",
    "ambiguous_contraction", "unresolved", "expanded", "excluded",
]


@dataclass(frozen=True)
class ListMarker:
    span: TextSpan
    kind: Literal["bullet", "numbered"]
    content_start: int


@dataclass(frozen=True)
class WordAlignment:
    word_index: int
    token_indices: tuple[int, ...]
    sentence_index: int | None
    paragraph_index: int | None


@dataclass(frozen=True)
class PunctuationMark:
    """The span gives the original symbol. The role describes its use."""

    span: TextSpan
    role: str
    category: str = "other"
    is_prose: bool = False
    is_sentence_terminal: bool = False
    spacing: str | None = None


@dataclass(frozen=True)
class PunctuationSequence:
    """One run of related marks, keeping the complete source span."""

    span: TextSpan
    kind: str
    spacing: str | None = None

    @property
    def length(self) -> int:
        return self.span.end - self.span.start


@dataclass(frozen=True)
class PunctuationPair:
    """Missing endpoints indicate unmatched delimiters. Depth starts at one."""

    kind: str
    opening: TextSpan | None
    closing: TextSpan | None
    depth: int

    @property
    def matched(self) -> bool:
        return self.opening is not None and self.closing is not None


@dataclass(frozen=True)
class ProcessedPassage:
    """One passage with all sequences in source order, including repetitions."""

    original_text: str
    words: tuple[WrittenWord, ...]
    sentences: tuple[TextSpan, ...] = ()
    paragraphs: tuple[TextSpan, ...] = ()
    numbers: tuple[NumberExpression, ...] = ()
    tokens: tuple[LinguisticToken, ...] = ()
    punctuation: tuple[PunctuationMark, ...] = ()
    special_numbers: tuple[SpecialNumberExpression, ...] = ()
    numerical_analysis: "NumericalAnalysis | None" = None
    list_markers: tuple[ListMarker, ...] = ()
    alignments: tuple[WordAlignment, ...] = ()
    spacy_version: str = ""
    model_version: str = ""
    word_kinds: tuple[WordKind, ...] = ()
    linguistic_version: str = ""
    punctuation_sequences: tuple[PunctuationSequence, ...] = ()
    punctuation_pairs: tuple[PunctuationPair, ...] = ()
    punctuation_version: str = ""

    @property
    def numerical_word_spans(self) -> tuple[TextSpan, ...]:
        """Return numerical content spans in original passage order.

        Ordinary and mixed numbers exclude their complete spans.
        Special expressions use their individual exclusion spans.
        """
        spans = [
            number.span
            for number in self.numbers
        ]

        for expression in self.special_numbers:
            spans.extend(expression.excluded_spans)

        return tuple(
            sorted(spans, key=lambda span: span.start)
        )

    @property
    def word_count(self) -> int:
        return len(self.words)

    @property
    def wording_terms(self) -> tuple[str, ...]:
        return tuple(word.wording for word in self.words if word.wording is not None)

    @property
    def content_terms(self) -> tuple[str, ...]:
        return tuple(term for word in self.words for term in word.content_terms)