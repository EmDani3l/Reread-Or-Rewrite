"""Bounded, editable English anchor patterns. No executable user expressions."""

from dataclasses import dataclass
from typing import Literal

PATTERN_VERSION = "1.0.0"
MAX_WORDS = 50
_CLAUSE = (",", ";", ":", "—", "–", "--")
_REFRAME = _CLAUSE + (".",)


@dataclass(frozen=True)
class PatternRule:
    key: str
    category: str
    label: str
    openings: tuple[str, ...]
    pivots: tuple[str, ...] = ()
    mode: Literal["pair", "clause", "degree"] = "pair"
    separators: tuple[str, ...] = ("",)
    initial: bool = False
    adjacent: bool = False
    gap: int = 20
    tail: int = 20
    priority: int = 0


PATTERNS = (
    PatternRule("not_about_but_about", "contrast", "It's not about X, it's about Y",
                ("it's not about", "it is not about", "it isn't about"),
                ("it's about", "it is about"), separators=_REFRAME, adjacent=True, priority=3),
    PatternRule("not_its", "contrast", "It's not X, it's Y",
                ("it's not", "it is not", "it isn't"), ("it's", "it is"),
                separators=_REFRAME, adjacent=True, priority=2),
    PatternRule("not_only_but_also", "contrast", "Not only X but also Y",
                ("not only",), ("but also",), separators=("", ","), priority=2),
    PatternRule("not_just_but", "contrast", "Not just X but Y",
                ("not just",), ("but also", "but"), separators=("", ","), priority=2),
    PatternRule("not_but", "contrast", "Not X but Y", ("not",), ("but",), separators=("", ",")),
    PatternRule("rather_than_clause", "contrast", "Rather than X, Y",
                ("rather than",), mode="clause", initial=True, separators=(",", "—")),
    PatternRule("instead_of_clause", "contrast", "Instead of X, Y",
                ("instead of",), mode="clause", initial=True, separators=(",", "—")),
    PatternRule("both_and", "parallel", "Both X and Y", ("both",), ("and",), gap=12),
    PatternRule("either_or", "parallel", "Either X or Y", ("either",), ("or",), gap=12),
    PatternRule("neither_nor", "parallel", "Neither X nor Y", ("neither",), ("nor",), gap=12),
    PatternRule("whether_or", "parallel", "Whether X or Y", ("whether",), ("or",)),
    PatternRule("from_to", "parallel", "From X to Y", ("from",), ("to",), gap=12),
    PatternRule("more_more", "parallel", "The more X, the more Y",
                ("the more",), ("the more",), separators=(",", "—"), initial=True),
    PatternRule("more_less", "parallel", "The more X, the less Y",
                ("the more",), ("the less",), separators=(",", "—"), initial=True),
    PatternRule("if_then", "conditional", "If X, then Y", ("if",), ("then",),
                separators=(",", ""), initial=True),
    PatternRule("although_clause", "conditional", "Although X, Y",
                ("although",), mode="clause", separators=(",",), initial=True),
    PatternRule("while_clause", "conditional", "While X, Y",
                ("while",), mode="clause", separators=(",",), initial=True),
    PatternRule("even_if_clause", "conditional", "Even if X, Y",
                ("even if",), mode="clause", separators=(",",), initial=True),
    PatternRule("key_to_is", "framing", "The key to X is Y", ("the key to",), ("is",)),
    PatternRule("one_of_is", "framing", "One of the X is Y", ("one of the",), ("is",)),
    PatternRule("comparative_adj", "degree", "More or less + adjective",
                ("more", "less"), mode="degree", tail=1),
    PatternRule("superlative_adj", "degree", "Most or least + adjective",
                ("most", "least"), mode="degree", tail=1),
)
