"""One evidence pool and measurement set per distinct original passage."""

from collections import Counter, defaultdict
from typing import Any

from .descriptive import PassageStatistics
from .ngrams import Segment, Source
from .passage import TextSpan
from .phrase_matching import Word
from .statistics_version import StatisticsMetadata
from .storage_json import record, require
from .storage_phrases import pack_indexes, read_indexes
from .storage_records import Reader, Writer, layout
from .stored_results import StoredPassage

_FIELDS = ("lengths", "sentences", "paragraphs", "vocabulary", "writing_habits", "formatting",
           "numerical", "spelling", "punctuation", "grammar", "phrases")


def pack_passage(passage, stats: PassageStatistics) -> dict:
    writer = Writer()
    source = stats.discovery.source
    evidence = {"words": writer.pack(source.words), "content": writer.pack(source.content),
                "segments": writer.pack(source.segments), "sentences": writer.pack(passage.sentences),
                "paragraphs": writer.pack(passage.paragraphs)}
    values = {key: writer.pack(getattr(stats, key)) for key in _FIELDS}
    evidence.update(writer.finish())
    return {"evidence": evidence, "measurements": values, "indexes": pack_indexes(stats.discovery)}


def _ordered(spans):
    return all(a.end <= b.start for a, b in zip(spans, spans[1:]))


def _vocabulary(view, p, window):
    size = p.word_count
    entries = view.entries
    require(len({e.term for e in entries}) == len(entries))
    indices = Counter()
    for rank, e in enumerate(entries, 1):
        require(e.rank == rank and e.written_word_count == size and e.frequency > 0)
        require(all(i < size for i in e.word_indices) and tuple(sorted(e.word_indices)) == e.word_indices)
        indices.update(e.word_indices)
        require(len(dict(e.original_forms)) == len(e.original_forms))
        require(dict(e.original_forms) ==
                Counter(p.word_spans[i].extract(p.original_text) for i in e.word_indices))
    require(Counter(view.occurrence_word_indices) == indices)
    require(view.occurrence_word_indices == tuple(sorted(view.occurrence_word_indices)))
    require(view.frequency_distribution == tuple(sorted(Counter(e.frequency for e in entries).items())))
    require(view.hapax_terms == tuple(e.term for e in entries if e.frequency == 1))
    require(view.dis_legomena_terms == tuple(e.term for e in entries if e.frequency == 2))
    mattr = view.mattr
    require(mattr.window_size == window and mattr.window_count == max(0, view.total_terms-window+1))
    require(all(0 <= x <= 100 for x in mattr.values))
    for value in (mattr.minimum, mattr.mean, mattr.maximum):
        require(value is not None and value <= 100 if mattr.values else value is None)


def _matches(table, p):
    size = len(p.sentences)
    require(table.sentence_count == size and table.total == len(table.matches))
    families = {entry.key: entry for entry in table.entries}
    require(len(families) == len(table.entries))
    groups = defaultdict(list)
    covered = set()
    for m in table.matches:
        require(bool(m.anchors))
        require(m.category == families[m.key].category and m.paragraph_index < len(p.paragraphs))
        require(bool(m.word_indices) and bool(m.sentence_indices))
        require(all(i < p.word_count for i in m.word_indices) and all(i < size for i in m.sentence_indices))
        require(all(b == a+1 for a, b in zip(m.word_indices, m.word_indices[1:])))
        require(m.span.start == p.word_spans[m.word_indices[0]].start
                and m.span.end == p.word_spans[m.word_indices[-1]].end)
        require(all(m.span.start <= s.start < s.end <= m.span.end for s in (*m.anchors, *m.sections)))
        groups[m.key].append(m)
        covered.update(m.sentence_indices)
    require(tuple(sorted(covered)) == table.covered_sentences)
    counts = dict(table.counts.counts)
    for entry in table.entries:
        require(entry.sentence_count == size and tuple(groups[entry.key]) == entry.matches
                and entry.variants.total == entry.count and counts.get(entry.key, 0) == entry.count)


def _check(p: StoredPassage, stats: PassageStatistics) -> None:
    source = stats.discovery.source
    n, ns, np = p.word_count, len(p.sentences), len(p.paragraphs)
    require(_ordered(p.word_spans) and _ordered(p.sentences) and _ordered(p.paragraphs))
    require(len(source.content) == n and stats.lengths.character_count == len(p.original_text))
    require(stats.lengths.word_lengths.values == tuple(s.end-s.start for s in p.word_spans))
    require(stats.lengths.character_count_without_whitespace <= len(p.original_text))
    require(stats.sentences.sentence_count == ns and stats.paragraphs.paragraph_count == np)
    require(stats.paragraphs.sentences_per_paragraph.count == np)
    require(sum(stats.sentences.words_per_sentence.values) + stats.sentences.unassigned_word_count == n)
    require(sum(stats.paragraphs.words_per_paragraph.values) == n)
    by_sentence = Counter(w.sentence for w in source.words)
    by_paragraph = Counter(w.paragraph for w in source.words)
    require(stats.sentences.words_per_sentence.values == tuple(by_sentence[i] for i in range(ns)))
    require(stats.sentences.unassigned_word_count == by_sentence[-1])
    require(stats.paragraphs.words_per_paragraph.values == tuple(by_paragraph[i] for i in range(np)))
    for w in source.words:
        require(-1 <= w.sentence < ns and 0 <= w.paragraph < np)
        paragraph = p.paragraphs[w.paragraph]
        require(paragraph.start <= w.span.start and w.span.end <= paragraph.end)
    for indices in (stats.lengths.reference_word_indices, stats.numerical.numerical_word_indices):
        require(tuple(sorted(set(indices))) == indices and all(i < n for i in indices))
    for i, token in enumerate(stats.grammar.parts.tokens):
        require(token.token_index == i and (token.sentence_index is None or token.sentence_index < ns))
        require(all(j < n for j in token.word_indices))
    for v in (stats.vocabulary.wording, stats.vocabulary.content):
        _vocabulary(v, p, stats.metadata.window_size)
    require(stats.phrases.phrase_version == stats.metadata.phrase_version
            and stats.phrases.pattern_version == stats.metadata.pattern_version)
    for summary in (stats.phrases.fixed, stats.phrases.patterns):
        _matches(summary, p)


def read_passage(data: dict, text: str, meta: StatisticsMetadata) -> tuple[StoredPassage, PassageStatistics]:
    record(data, "evidence measurements indexes")
    e = record(data["evidence"], "spans matches words content segments sentences paragraphs")
    reader = Reader()
    reader.pools(e, len(text))
    words = reader.unpack(tuple[Word, ...], e["words"])
    reader.word_count = len(words)
    sentences = reader.unpack(tuple[TextSpan, ...], e["sentences"])
    paragraphs = reader.unpack(tuple[TextSpan, ...], e["paragraphs"])
    p = StoredPassage(text, sentences, paragraphs, tuple(w.span for w in words))
    source = Source(text, words, reader.unpack(tuple[bool, ...], e["content"]),
                    len(sentences), reader.unpack(tuple[Segment, ...], e["segments"]))
    indexes = read_indexes(data["indexes"], source, meta.discovery)
    values = record(data["measurements"], " ".join(_FIELDS))
    types = dict(layout(PassageStatistics))
    fields: dict[str, Any] = {k: reader.unpack(types[k], values[k]) for k in _FIELDS}
    stats = PassageStatistics(**fields, discovery=indexes, metadata=meta)
    _check(p, stats)
    return p, stats
