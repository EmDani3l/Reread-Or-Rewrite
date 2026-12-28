"""Statistics from existing punctuation annotations and sentence boundaries."""

from bisect import bisect_left
from dataclasses import dataclass

from .measures import DistributionStatistics, distribution
from .occurrences import OccurrenceTable, occurrence_table
from .passage import ProcessedPassage, PunctuationSequence, TextSpan


@dataclass(frozen=True)
class DashStatistics:
    types: OccurrenceTable
    spacing: OccurrenceTable


@dataclass(frozen=True)
class PairedPunctuationStatistics:
    quotes: OccurrenceTable
    quote_styles: OccurrenceTable
    brackets: OccurrenceTable
    unmatched: OccurrenceTable
    nested: OccurrenceTable
    max_quote_depth: int
    max_bracket_depth: int
    parenthetical_word_counts: DistributionStatistics


@dataclass(frozen=True)
class SequenceStatistics:
    kinds: OccurrenceTable
    exact: OccurrenceTable
    lengths: DistributionStatistics


@dataclass(frozen=True)
class PunctuationStatistics:
    prose: OccurrenceTable
    raw: OccurrenceTable
    specialised: OccurrenceTable
    dashes: DashStatistics
    pairs: PairedPunctuationStatistics
    sequences: SequenceStatistics
    sentence_endings: OccurrenceTable


def _pairs(p: ProcessedPassage) -> PairedPunctuationStatistics:
    quotes = []
    styles = []
    brackets = []
    unmatched = []
    nested = []
    lengths = []
    starts = [w.span.start for w in p.words]
    stacks: dict[str, list[int]] = {"quote": [], "bracket": []}
    depths = {"quote": 0, "bracket": 0}
    for pair in p.punctuation_pairs:
        opening, closing = pair.opening, pair.closing
        if opening is None or closing is None:
            mark = opening or closing
            if mark is not None:
                unmatched.append((pair.kind, mark))
            continue

        span = TextSpan(opening.start, closing.end)
        family = "quote" if pair.kind in {"single_quote", "double_quote"} else "bracket"
        # Pairs arrive in opening order. Ignore other families and unmatched marks.
        stack = stacks[family]
        while stack and stack[-1] <= span.start:
            stack.pop()
        if stack:
            nested.append((family, span))
        stack.append(span.end)
        depths[family] = max(depths[family], len(stack))

        if family == "quote":
            quotes.append((pair.kind, span))
            straight = p.original_text[span.start] in "'\""
            styles.append(("straight" if straight else "curly", span))
        else:
            brackets.append((pair.kind, span))
            if pair.kind == "parenthesis":
                lengths.append(bisect_left(starts, closing.start) - bisect_left(starts, opening.end))

    n = p.word_count
    return PairedPunctuationStatistics(
        quotes=occurrence_table(quotes, n),
        quote_styles=occurrence_table(styles, n),
        brackets=occurrence_table(brackets, n),
        unmatched=occurrence_table(unmatched, n),
        nested=occurrence_table(nested, n),
        max_quote_depth=depths["quote"],
        max_bracket_depth=depths["bracket"],
        parenthetical_word_counts=distribution(lengths),
    )


def _sequence_kind(seq: PunctuationSequence, text: str) -> str:
    if seq.kind == "repeated":
        if text[seq.span.start] == "!":
            return "repeated_exclamation"
        if text[seq.span.start] == "?":
            return "repeated_question"
    return seq.kind


def _endings(p: ProcessedPassage) -> OccurrenceTable:
    """Use only marked terminals, even when followed by closing delimiters."""
    ends = {s.span.end: s for s in p.punctuation_sequences}
    marks = iter(m for m in p.punctuation if m.is_sentence_terminal)
    mark = next(marks, None)
    hits = []
    for sentence in p.sentences:
        while mark is not None and mark.span.start < sentence.start:
            mark = next(marks, None)
        if mark is None or mark.span.start >= sentence.end:
            hits.append(("none", sentence))
            continue
        seq = ends.get(mark.span.end)
        if seq is not None and seq.span.start >= sentence.start:
            kind = _sequence_kind(seq, p.original_text)
            hits.append(("ellipsis" if "ellipsis" in kind else kind, seq.span))
        else:
            hits.append((mark.category, mark.span))
        mark = next(marks, None)
    return occurrence_table(hits, p.word_count)


def calculate_punctuation(p: ProcessedPassage) -> PunctuationStatistics:
    """Mirror the three Phase 3.6C views, retaining locations for highlights."""
    n = p.word_count
    text = p.original_text
    prose = []
    raw = []
    specialised = []
    dashes = []
    spacing = []
    grouped: set[int] = set()
    sequences = p.punctuation_sequences
    for seq in sequences:
        if seq.kind in {"ellipsis", "extended_ellipsis"}:
            prose.append(("ellipsis", seq.span))
        elif seq.kind in {"double_hyphen", "dash_run"}:
            prose.append((seq.kind, seq.span))
            dashes.append((seq.kind, seq.span))
            spacing.append((seq.spacing or "unspecified", seq.span))
        else:
            continue
        grouped.update(range(seq.span.start, seq.span.end))

    for mark in p.punctuation:
        span = mark.span
        raw.append((span.extract(text), span))
        if not mark.is_prose:
            specialised.append((mark.role, span))
        elif span.start not in grouped:
            prose.append((mark.category, span))
            if mark.role == "dash":
                dashes.append((mark.category, span))
                spacing.append((mark.spacing or "unspecified", span))

    return PunctuationStatistics(
        prose=occurrence_table(prose, n),
        raw=occurrence_table(raw, n),
        specialised=occurrence_table(specialised, n),
        dashes=DashStatistics(occurrence_table(dashes, n), occurrence_table(spacing, n)),
        pairs=_pairs(p),
        sequences=SequenceStatistics(
            kinds=occurrence_table(((_sequence_kind(s, text), s.span) for s in sequences), n),
            exact=occurrence_table(((s.span.extract(text), s.span) for s in sequences), n),
            lengths=distribution(s.length for s in sequences),
        ),
        sentence_endings=_endings(p),
    )
