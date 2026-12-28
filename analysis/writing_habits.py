"""Word choices, case, whitespace, list formatting and spelling evidence."""

import re
from dataclasses import dataclass

from .measures import percentage
from .normalisation import BRITISH_TO_AMERICAN
from .occurrences import OccurrenceTable, occurrence_table
from .passage import ProcessedPassage, TextSpan
from .words import DOTTED_INITIALS

_US = frozenset(BRITISH_TO_AMERICAN.values())
_BREAK = re.compile(r"\r\n|[\r\n]")


@dataclass(frozen=True)
class WritingHabitStatistics:
    counts: OccurrenceTable
    contractions: OccurrenceTable
    compounds: OccurrenceTable


@dataclass(frozen=True)
class FormattingStatistics:
    case: OccurrenceTable
    list_items: OccurrenceTable
    whitespace: OccurrenceTable


@dataclass(frozen=True)
class SpellingStatistics:
    british: OccurrenceTable
    american: OccurrenceTable
    mixed_pairs: tuple[tuple[str, str], ...]

    @property
    def total(self) -> int:
        return self.british.total + self.american.total

    @property
    def british_percentage(self) -> float | None:
        return percentage(self.british.total, self.total)

    @property
    def american_percentage(self) -> float | None:
        return percentage(self.american.total, self.total)

    @property
    def dominant_share(self) -> float | None:
        return percentage(max(self.british.total, self.american.total), self.total)

    @property
    def distinct_british(self) -> int:
        return len(self.british.rows)

    @property
    def distinct_american(self) -> int:
        return len(self.american.rows)


def _case(raw: str) -> str | None:
    cased = "".join(c for c in raw if c.lower() != c.upper())
    if not cased:
        return None
    if cased.isupper():
        return "uppercase"
    if cased.islower():
        return "lowercase"
    if cased[0].isupper() and cased[1:].islower():
        return "initial_capital"
    return "mixed_case"


def _whitespace(text: str):
    for match in re.finditer(r" {2,}|\t", text):
        yield ("tab" if match[0] == "\t" else "repeated_spaces"), TextSpan(*match.span())
    start = 0
    for match in _BREAK.finditer(text):
        yield "line_break", TextSpan(*match.span())
        if not text[start:match.start()].strip():
            yield "blank_line", TextSpan(start, match.end())
        start = match.end()


def calculate_writing_habits(
    p: ProcessedPassage, reference_indices: tuple[int, ...]
) -> tuple[WritingHabitStatistics, FormattingStatistics, SpellingStatistics]:
    n = p.word_count
    references = set(reference_indices)
    email_positions = {m.span.start for m in p.punctuation if m.role == "email"}
    habits: list[tuple[str, TextSpan]] = []
    contractions = []
    compounds = []
    capitalisation = []
    british = []
    american = []

    for i, word in enumerate(p.words):
        span = word.span
        raw = span.extract(p.original_text)
        if i in references:
            email = any(j in email_positions for j in range(span.start, span.end))
            habits.append(("email" if email else "url", span))
            continue
        if word.wording is None:
            continue
        kind = p.word_kinds[i] if i < len(p.word_kinds) else "ordinary"
        if word.is_contraction:
            contractions.append((word.wording, span))
            habits.append(("contraction", span))
            habits.append(("ambiguous_contraction" if kind == "ambiguous_contraction"
                           else "confirmed_contraction", span))
        if kind == "compound":
            compounds.append((word.wording, span))
            habits.append(("compound", span))
        elif kind in {"possessive", "unresolved"}:
            habits.append((kind, span))

        if re.fullmatch(DOTTED_INITIALS, raw):
            habits.append(("dotted_initialism", span))
            continue
        if kind == "protected":
            habits.append(("technical", span))
            continue
        style = _case(raw)
        if style is not None:
            capitalisation.append((style, span))
        if word.wording in BRITISH_TO_AMERICAN:
            british.append((word.wording, span))
        elif word.wording in _US:
            american.append((word.wording, span))

    uk = occurrence_table(british, n)
    us = occurrence_table(american, n)
    uk_keys = {key for key, _ in uk.rows}
    us_keys = {key for key, _ in us.rows}
    mixed = tuple((a, b) for a, b in BRITISH_TO_AMERICAN.items() if a in uk_keys and b in us_keys)
    return (
        WritingHabitStatistics(occurrence_table(habits, n), occurrence_table(contractions, n),
                               occurrence_table(compounds, n)),
        FormattingStatistics(
            occurrence_table(capitalisation, n),
            occurrence_table(((m.kind, m.span) for m in p.list_markers), n),
            occurrence_table(_whitespace(p.original_text), n),
        ),
        SpellingStatistics(uk, us, mixed),
    )
