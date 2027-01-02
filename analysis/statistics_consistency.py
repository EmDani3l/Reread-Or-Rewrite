"""Opt-in checks against prepared data. Never include source text in errors."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import fields
from math import isclose
from typing import TYPE_CHECKING

from .failure_context import operation
from .grammar import ELIGIBLE, FUNCTION, LEXICAL, GrammaticalToken, annotated_tokens, subtype
from .lexical_diversity import calculate_mattr
from .measures import distribution, percentage
from .normalisation import BRITISH_TO_AMERICAN, normalise_word
from .occurrences import OccurrenceTable
from .passage import ProcessedPassage, TextSpan
from .pattern_definitions import PATTERNS, PATTERN_VERSION
from .phrase_definitions import PHRASES, PHRASE_VERSION
from .phrase_matching import prepare_words
from .phrase_statistics import summarise
from .phrases import match_phrases
from .punctuation import punctuation_counts
from .sentence_patterns import match_patterns
from .run import ProcessedRun
from .statistics_checks import (
    StatisticsConsistencyError as StatisticsConsistencyError,
    check_comparison, check_indexes, require as _require,
)
from .statistics_version import StatisticsMetadata
from .vocabulary import VocabularyStatistics
from .word_groups import calculate_groups

if TYPE_CHECKING:
    from .descriptive import PassageStatistics, RunStatistics


def _shares(values: tuple[float | None, ...], population: int) -> None:
    if not population:
        _require(all(v is None for v in values), "Expected unavailable percentages.")
        return
    numbers = [v for v in values if v is not None]
    _require(len(numbers) == len(values) and all(0 <= v <= 100 for v in numbers)
             and isclose(sum(numbers), 100.0), "Invalid percentage breakdown.")


def _structure(p: ProcessedPassage, s: PassageStatistics) -> None:
    length, sentences, paragraphs = s.lengths, s.sentences, s.paragraphs
    text = p.original_text
    _require(length.character_count == len(text)
             and length.character_count_without_whitespace == sum(not c.isspace() for c in text),
             "Character counts disagree.")
    for spans in (p.sentences, p.paragraphs, tuple(w.span for w in p.words)):
        _require(all(0 <= a.start < a.end <= len(text) for a in spans), "Invalid source span.")
    _require(length.word_lengths == distribution(w.span.end - w.span.start for w in p.words),
             "Word lengths disagree.")
    _require(len(p.alignments) == p.word_count, "Missing word alignments.")
    by_sentence = Counter(a.sentence_index for a in p.alignments)
    by_paragraph = Counter(a.paragraph_index for a in p.alignments)
    _require(sentences.words_per_sentence == distribution(
        by_sentence[i] for i in range(len(p.sentences))
    ) and sentences.unassigned_word_count == by_sentence[None]
        and sum(sentences.words_per_sentence.values) + by_sentence[None] == p.word_count,
        "Sentence word counts disagree.")
    _require(paragraphs.words_per_paragraph == distribution(
        by_paragraph[i] for i in range(len(p.paragraphs))
    ) and sum(paragraphs.words_per_paragraph.values) == p.word_count,
        "Paragraph word counts disagree.")
    counts = [0] * len(p.paragraphs)
    i = 0
    for sentence in p.sentences:
        while i < len(counts) and p.paragraphs[i].end <= sentence.start:
            i += 1
        _require(i < len(counts) and p.paragraphs[i].start <= sentence.start
                 and sentence.end <= p.paragraphs[i].end, "Invalid sentence location.")
        counts[i] += 1
    singles = counts.count(1)
    _require(paragraphs.sentences_per_paragraph == distribution(counts)
             and paragraphs.single_sentence_count == singles
             and paragraphs.single_sentence_percentage == percentage(singles, len(counts)),
             "Paragraph sentence counts disagree.")
    for bands, values in ((length.word_length_bands, length.word_lengths),
                          (sentences.sentence_length_bands, sentences.words_per_sentence)):
        _require(all(count >= 0 for _, count in bands)
                 and sum(count for _, count in bands) == values.count, "Invalid length bands.")


def _vocabulary(p: ProcessedPassage, view: VocabularyStatistics,
                window: int, *, content: bool) -> None:
    terms = p.content_terms if content else p.wording_terms
    if content:
        indices = tuple(i for i, w in enumerate(p.words) for _ in w.content_terms)
    else:
        indices = tuple(i for i, w in enumerate(p.words) if w.wording is not None)
    _require(indices == view.occurrence_word_indices and len(terms) == len(indices),
             "Vocabulary occurrence indices disagree.")
    positions: dict[str, list[int]] = defaultdict(list)
    for term, index in zip(terms, indices, strict=True):
        positions[term].append(index)
    ranked = sorted(positions, key=lambda t: (-len(positions[t]), t.casefold(), t))
    _require([e.term for e in view.entries] == ranked, "Vocabulary ranking disagrees.")
    for rank, entry in enumerate(view.entries, 1):
        expected = positions[entry.term]
        _require(entry.rank == rank and entry.word_indices == tuple(expected)
                 and entry.written_word_count == p.word_count, "Invalid vocabulary evidence.")
        forms = Counter(p.words[i].span.extract(p.original_text) for i in expected)
        _require(len(forms) == len(entry.original_forms) and dict(entry.original_forms) == forms,
                 "Original forms disagree.")
    frequencies = Counter(len(v) for v in positions.values())
    _require(view.frequency_distribution == tuple(sorted(frequencies.items()))
             and sum(e.frequency for e in view.entries) == len(terms)
             and view.additional_occurrences == len(terms) - len(positions),
             "Term frequencies disagree.")
    for freq, names in ((1, view.hapax_terms), (2, view.dis_legomena_terms)):
        _require(names == tuple(t for t in ranked if len(positions[t]) == freq),
                 "Rare term classification disagrees.")
    _shares((view.ttr, view.repetition_rate), len(terms))
    _require(view.mattr.window_count == max(0, len(terms) - window + 1)
             and view.mattr == calculate_mattr(terms, window), "Invalid MATTR windows.")


def _spans(table: OccurrenceTable) -> Counter[TextSpan]:
    return Counter(span for _, group in table.rows for span in group)


def _tables(p: ProcessedPassage, s: PassageStatistics) -> None:
    punct = s.punctuation
    sections = (s.writing_habits, s.formatting, s.numerical, s.spelling, punct,
                punct.dashes, punct.pairs, punct.sequences, s.grammar.parts,
                *s.grammar.parts.categories, s.grammar.groups, s.grammar.composition,
                s.grammar.sentences)
    for section in sections:
        for field in fields(section):
            table = getattr(section, field.name)
            if not isinstance(table, OccurrenceTable):
                continue
            name = f"{type(section).__name__}.{field.name}"
            _require(table.word_count == p.word_count
                     and table.total == sum(len(group) for _, group in table.rows),
                     f"Invalid denominator or total in {name}.")
            _require(len(dict(table.rows)) == len(table.rows)
                     and tuple(sorted(table.counts, key=lambda x: (-x[1], x[0].casefold(), x[0])))
                     == table.counts, f"Invalid ranking in {name}.")
            for _, group in table.rows:
                _require(bool(group), f"Empty evidence in {name}.")
                previous = -1
                for span in group:
                    _require(0 <= span.start < span.end <= len(p.original_text)
                             and span.start >= previous, f"Invalid evidence in {name}.")
                    previous = span.start


def _habits(p: ProcessedPassage, s: PassageStatistics) -> None:
    h = s.writing_habits
    counts = h.counts
    _require(Counter(counts.spans("contraction")) == _spans(h.contractions)
             == Counter(counts.spans("confirmed_contraction") + counts.spans("ambiguous_contraction"))
             == Counter(w.span for w in p.words if w.is_contraction and w.wording is not None),
             "Contraction totals disagree.")
    _require(_spans(h.compounds) == Counter(counts.spans("compound")), "Compound totals disagree.")
    words = {w.span: w.wording for w in p.words}
    for table in (h.compounds, h.contractions, s.spelling.british, s.spelling.american):
        _require(all(words.get(span) == label for label, group in table.rows for span in group),
                 "Wording evidence disagrees.")
    _require(all(span in words for span in _spans(s.formatting.case)), "Invalid case evidence.")
    _require(Counter((k, span) for k, group in s.formatting.list_items.rows for span in group)
             == Counter((m.kind, m.span) for m in p.list_markers), "List markers disagree.")
    refs = s.lengths.reference_word_indices
    _require(tuple(sorted(set(refs))) == refs and all(0 <= i < p.word_count for i in refs)
             and Counter(p.words[i].span for i in refs)
             == Counter(counts.spans("email") + counts.spans("url")), "Addresses disagree.")
    remaining = p.word_count - len(refs)
    chars = sum(s.lengths.word_lengths.values) - sum(s.lengths.word_lengths.values[i] for i in refs)
    _require(s.lengths.average_word_length_excluding_references
             == (chars / remaining if remaining else None), "Reference-adjusted mean disagrees.")
    spelling = s.spelling
    british = dict(spelling.british.counts)
    american = dict(spelling.american.counts)
    _require(set(british) <= BRITISH_TO_AMERICAN.keys()
             and set(american) <= set(BRITISH_TO_AMERICAN.values())
             and spelling.mixed_pairs == tuple((uk, us) for uk, us in BRITISH_TO_AMERICAN.items()
                                                if uk in british and us in american),
             "Invalid spelling pairs.")
    _shares((spelling.british_percentage, spelling.american_percentage), spelling.total)
    _require(spelling.dominant_share == percentage(
        max(spelling.british.total, spelling.american.total), spelling.total
    ), "Dominant spelling share disagrees.")


def _numbers(p: ProcessedPassage, s: PassageStatistics) -> None:
    n = s.numerical
    accepted = Counter(x.span for x in (*p.numbers, *p.special_numbers))
    _require(_spans(n.categories) == accepted, "Numerical expressions disagree.")
    if p.numerical_analysis is not None:
        _require(accepted == Counter(x.span for x in p.numerical_analysis.expressions),
                 "Accepted numerical spans disagree.")
    forms = ("digits", "spelled_out", "mixed")
    _require(_spans(n.representations) == Counter(x.span for x in p.numbers)
             and all(n.categories.spans(k) == n.representations.spans(k) for k in forms),
             "Independent numerical expressions disagree.")
    _shares(tuple(n.representations.share(k) for k in forms), n.representations.total)
    _require(_spans(n.date_styles) == Counter(n.categories.spans("date"))
             and _spans(n.clock_styles) == Counter(n.categories.spans("time"))
             and _spans(n.range_styles) == Counter(n.categories.spans("range")
                                                   + n.categories.spans("mixed_range")),
             "Numerical format counts disagree.")
    _require(all(span in accepted for span in _spans(n.attributes)), "Invalid numerical attribute.")
    excluded = iter(p.numerical_word_spans)
    current = next(excluded, None)
    indices = []
    for i, word in enumerate(p.words):
        while current is not None and current.end <= word.span.start:
            current = next(excluded, None)
        if current is not None and current.start < word.span.end:
            indices.append(i)
    _require(n.numerical_word_indices == tuple(indices), "Numerical word indices disagree.")


def _punctuation(p: ProcessedPassage, s: PassageStatistics) -> None:
    t = s.punctuation
    _require(dict(t.raw.counts) == punctuation_counts(p, "raw")
             and dict(t.prose.counts) == punctuation_counts(p)
             and dict(t.specialised.counts) == punctuation_counts(p, "specialised"),
             "Punctuation classification disagrees.")
    _require(_spans(t.raw) == Counter(m.span for m in p.punctuation)
             and all(a.extract(p.original_text) == key for key, group in t.raw.rows for a in group),
             "Raw punctuation positions disagree.")
    grouped = {x.span: ("ellipsis" if "ellipsis" in x.kind else x.kind)
               for x in p.punctuation_sequences
               if x.kind in {"ellipsis", "extended_ellipsis", "double_hyphen", "dash_run"}}
    covered = {i for a in grouped for i in range(a.start, a.end)}
    prose = {m.span: m.category for m in p.punctuation if m.is_prose and m.span.start not in covered}
    prose.update(grouped)
    specialised = {m.span: m.role for m in p.punctuation if not m.is_prose}
    for table, expected in ((t.prose, prose), (t.specialised, specialised)):
        _require(len(expected) == table.total
                 and {a: k for k, group in table.rows for a in group} == expected,
                 "Punctuation evidence disagrees.")
    _require(_spans(t.dashes.types) == _spans(t.dashes.spacing), "Dash spacing disagrees.")
    pairs = t.pairs
    _require(_spans(pairs.quotes) == _spans(pairs.quote_styles)
             and pairs.quotes.total + pairs.brackets.total == sum(x.matched for x in p.punctuation_pairs)
             and pairs.unmatched.total == sum(not x.matched for x in p.punctuation_pairs)
             and pairs.parenthetical_word_counts.count == pairs.brackets.count("parenthesis"),
             "Paired punctuation disagrees.")
    seq = t.sequences
    _require(seq.lengths == distribution(x.length for x in p.punctuation_sequences)
             and _spans(seq.exact) == _spans(seq.kinds) == Counter(x.span for x in p.punctuation_sequences)
             and all(a.extract(p.original_text) == key for key, group in seq.exact.rows for a in group),
             "Punctuation sequences disagree.")
    endings = sorted(_spans(t.sentence_endings).elements(), key=lambda a: a.start)
    _require(len(endings) == len(p.sentences)
             and all(sentence.start <= a.start < a.end <= sentence.end
                     for a, sentence in zip(endings, p.sentences)), "Sentence endings disagree.")


def _grammar(p: ProcessedPassage, s: PassageStatistics) -> None:
    g = s.grammar
    parts = g.parts
    tokens = parts.tokens
    _require(tokens == annotated_tokens(p, s.lengths.reference_word_indices),
             "Grammatical tokens disagree with preprocessing.")
    _require(tuple(c.pos for c in parts.categories) == ELIGIBLE
             and tuple(c.pos for c in g.sentences.categories) == ELIGIBLE,
             "Missing or duplicated grammatical categories.")

    def evidence(table: OccurrenceTable) -> Counter[tuple[str, TextSpan]]:
        return Counter((key, span) for key, group in table.rows for span in group)

    _require(evidence(parts.raw_pos) == Counter((t.pos, t.span) for t in tokens)
             and evidence(parts.excluded) == Counter((t.exclusion, t.span) for t in tokens
                                                      if t.exclusion is not None)
             and parts.pos.total + parts.excluded.total == len(p.tokens),
             "Invalid grammatical exclusion breakdown.")
    _require(sum(cat.total for cat in parts.categories) == parts.pos.total
             and parts.raw_pos.total == len(tokens), "Grammatical populations disagree.")
    _shares(tuple(parts.pos.share(pos) for pos in ELIGIBLE), parts.pos.total)
    by_pos: dict[str, list[GrammaticalToken]] = defaultdict(list)
    first: dict[int, GrammaticalToken] = {}
    for i, token in enumerate(tokens):
        _require(token.token_index == i and token.span == p.tokens[i].span
                 and all(0 <= j < len(p.words) and p.words[j].span.start < token.span.end
                         and p.words[j].span.end > token.span.start for j in token.word_indices),
                 "Grammatical highlighting disagrees with source.")
        if token.exclusion is None:
            by_pos[token.pos].append(token)
        if token.sentence_index is not None and token.exclusion in {None, "numerical"}:
            first.setdefault(token.sentence_index, token)
    for cat, summary in zip(parts.categories, g.sentences.categories, strict=True):
        group = by_pos[cat.pos]
        _require(parts.pos.spans(cat.pos) == tuple(t.span for t in group)
                 and evidence(cat.forms) == Counter((t.form, t.span) for t in group)
                 and evidence(cat.lemmas) == Counter((t.lemma, t.span) for t in group)
                 and evidence(cat.tags) == Counter((t.tag, t.span) for t in group),
                 "Part-of-speech evidence disagrees.")
        _require(evidence(cat.degree) == Counter(
            (subtype(t.pos, t.tag), t.span) for t in group if t.pos in {"ADJ", "ADV"}
        ) and evidence(cat.number) == Counter(
            (subtype(t.pos, t.tag), t.span) for t in group if t.pos in {"NOUN", "PROPN"}
        ), "Grammatical subtype evidence disagrees.")
        counts = Counter(t.sentence_index for t in group)
        _require(summary.counts == distribution(counts[i] for i in range(len(p.sentences)))
                 and summary.unassigned == counts[None], "Grammatical sentence counts disagree.")
    _require(evidence(parts.ly_adverbs) == Counter((t.form, t.span) for t in by_pos["ADV"]
                                                  if t.form.endswith("ly")),
             "Invalid adverb ending evidence.")
    _require(g.groups == calculate_groups(p, parts), "Word group evidence disagrees.")
    c = g.composition
    _require((c.noun_count, c.verb_count, c.adjective_count, c.adverb_count)
             == (len(by_pos["NOUN"]) + len(by_pos["PROPN"]), len(by_pos["VERB"]),
                 len(by_pos["ADJ"]), len(by_pos["ADV"])), "Grammatical ratios disagree.")
    _require(evidence(c.classes) == Counter(
        ("lexical" if pos in LEXICAL else "function" if pos in FUNCTION else "other", t.span)
        for pos, group in by_pos.items() for t in group
    ), "Grammatical composition disagrees.")
    _shares((c.lexical_density, c.function_percentage, c.classes.share("other")), parts.pos.total)

    openings = []
    forms = []
    for i, sentence in enumerate(p.sentences):
        if i not in first:
            openings.append(("none", sentence))
            continue
        t = first[i]
        span = p.words[t.word_indices[0]].span if t.word_indices else t.span
        openings.append(("NUM" if t.exclusion == "numerical" else t.pos, span))
        forms.append((normalise_word(span.extract(p.original_text)), span))
    _require(evidence(g.sentences.opening_pos) == Counter(openings)
             and evidence(g.sentences.opening_words) == Counter(forms),
             "Sentence openings disagree.")


def _phrases(p: ProcessedPassage, s: PassageStatistics) -> None:
    result = s.phrases
    _require(result.phrase_version == PHRASE_VERSION and result.pattern_version == PATTERN_VERSION,
             "Incompatible phrase definitions.")
    for summary, catalogue in ((result.fixed, PHRASES), (result.patterns, PATTERNS)):
        last = 0
        for m in summary.matches:
            indices = m.word_indices
            _require(bool(indices) and 0 <= indices[0] <= indices[-1] < p.word_count
                     and indices == tuple(range(indices[0], indices[-1]+1)),
                     "Invalid phrase word indices.")
            _require(m.span == TextSpan(p.words[indices[0]].span.start, p.words[indices[-1]].span.end)
                     and m.span.start >= last, "Invalid phrase extent or order.")
            last = m.span.end if summary is result.fixed else m.span.start
            sentences = tuple(dict.fromkeys(p.alignments[i].sentence_index for i in indices))
            _require(m.sentence_indices == sentences and 1 <= len(sentences) <= 2
                     and all(p.alignments[i].paragraph_index == m.paragraph_index for i in indices),
                     "Invalid phrase boundaries.")
            pieces = sorted((*m.anchors, *m.sections), key=lambda a: a.start)
            _require(bool(m.anchors) and pieces[0].start == m.span.start and pieces[-1].end == m.span.end
                     and all(a.start < a.end for a in pieces)
                     and all(a.end <= b.start for a, b in zip(pieces, pieces[1:])),
                     "Invalid phrase evidence.")
        _require(summary == summarise(p, summary.matches, catalogue),
                 "Phrase counts, variants or coverage disagree.")
    words = prepare_words(p, s.grammar, s.lengths.reference_word_indices,
                          s.numerical.numerical_word_indices)
    _require(result.fixed.matches == match_phrases(words)
             and result.patterns.matches == match_patterns(words), "Phrase matches disagree with source.")
    check_indexes(p, words, s.discovery, s.metadata.discovery)


def check_passage_statistics(p: ProcessedPassage, s: PassageStatistics) -> None:
    """Validate an existing result without model execution or changing its source."""
    try:
        expected = StatisticsMetadata.for_passage(p, s.metadata.window_size, s.metadata.discovery)
        _require(s.metadata == expected, "Statistics metadata disagrees.")
        _structure(p, s)
        _vocabulary(p, s.vocabulary.wording, s.metadata.window_size, content=False)
        _vocabulary(p, s.vocabulary.content, s.metadata.window_size, content=True)
        _tables(p, s)
        _habits(p, s)
        _numbers(p, s)
        _punctuation(p, s)
        _grammar(p, s)
        _phrases(p, s)
    except StatisticsConsistencyError:
        raise
    except (TypeError, ValueError, AttributeError, IndexError, KeyError) as exc:
        raise StatisticsConsistencyError("Malformed statistics or source annotations.") from exc


def _run(run: ProcessedRun, report: RunStatistics) -> None:
    """Check each shared result once and identify failures by one-based position."""
    _require(run.is_valid and run.passage_count == report.passage_count, "Invalid run size.")
    expected = StatisticsMetadata(report.metadata.window_size, run.versions,
                                  discovery=report.metadata.discovery)
    _require(report.metadata == expected, "Run metadata disagrees.")
    seen: dict[int, PassageStatistics] = {}
    for i, (p, s) in enumerate(zip(run.passages, report.passages, strict=True), 1):
        try:
            _require(s.metadata.window_size == report.metadata.window_size
                     and s.metadata.discovery == report.metadata.discovery
                     and (s.metadata.preprocessing is None or s.metadata.preprocessing == run.versions),
                     "Inconsistent calculation settings.")
            if id(p) in seen:
                _require(s is seen[id(p)], "Duplicate passage result was not reused.")
            else:
                with operation("consistency", i):
                    check_passage_statistics(p, s)
                seen[id(p)] = s
        except StatisticsConsistencyError as exc:
            raise StatisticsConsistencyError(f"Text {i}. {exc}") from exc
    discoveries = tuple(s.discovery for s in report.passages)
    check_comparison(report.discovery, discoveries)


def check_run_statistics(run: ProcessedRun, report: RunStatistics) -> None:
    """Convert malformed run structures to safe, consistent diagnostic errors."""
    try:
        _run(run, report)
    except StatisticsConsistencyError:
        raise
    except (TypeError, ValueError, AttributeError, IndexError, KeyError) as exc:
        raise StatisticsConsistencyError("Malformed run statistics or source annotations.") from exc
