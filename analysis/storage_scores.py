"""Store canonical pairs and rebind evidence to shared passage indexes."""

from itertools import combinations

from .cosine import CosineSummary
from .descriptive import RunStatistics
from .pairwise import PassagePair
from .phrase_similarity import PairPhrases, PhraseComparison, PhraseVector
from .similarity import PairwiseComparison, SimilarityReport
from .similarity_evidence import ComparisonInputs
from .similarity_scores import SimilarityScore
from .similarity_version import SimilarityMetadata
from .storage_json import array, integer, record, require
from .storage_records import Reader, Writer
from .vocabulary_similarity import VocabularyComparison


def pack_scores(report: SimilarityReport) -> dict:
    pack = Writer().pack

    def view(item):
        return {"shared_count": item.shared_count, "jaccard": pack(item.jaccard),
                "first_coverage": pack(item.first_coverage), "second_coverage": pack(item.second_coverage),
                "dot_product": item.dot_product, "cosine": pack(item.cosine)}

    return {"pairs": [{"first": p.positions.first, "second": p.positions.second,
                       "wording": view(p.wording), "content": view(p.content),
                       "phrases": {"wording": [view(v) for v in p.phrases.wording],
                                   "normalised": [view(v) for v in p.phrases.normalised]}}
                      for p in report.pairs]}


def _scores(data, first, second, *, phrase=False, expected=None):
    record(data, "shared_count jaccard first_coverage second_coverage dot_product cosine")
    unpack = Reader().unpack
    scores = tuple(unpack(SimilarityScore, data[k])
                   for k in ("jaccard", "first_coverage", "second_coverage", "cosine"))
    a, b = ((first.index.distinct, second.index.distinct) if phrase
            else (len(first.entries), len(second.entries)))
    shared = integer(data["shared_count"], 0, min(a, b))
    if expected is not None:
        require(shared == expected)
    dot = integer(data["dot_product"])
    require((dot > 0) == (shared > 0) and dot**2 <= first.squared_magnitude * second.squared_magnitude)
    if not a or not b:
        reason = "no_ngrams_" if phrase else "no_vocabulary_"
        reason += "both" if not a and not b else "second" if a else "first"
        require(all(s.reason == reason and s.value is None for s in scores))
    else:
        require(all(s.available and (s.value > 0) == (shared > 0) for s in scores))
        require(scores[0].value <= min(scores[1].value, scores[2].value))
        require((scores[0].value == 1) == (shared == a == b))
        require((scores[1].value == 1) == (shared == a))
        require((scores[2].value == 1) == (shared == b))
    return shared, *scores[:3], CosineSummary(dot, scores[3])


def read_scores(data: dict, stats: RunStatistics, metadata: SimilarityMetadata) -> SimilarityReport:
    record(data, "pairs")
    size = stats.passage_count
    config = stats.metadata.discovery
    inputs: dict[int, ComparisonInputs] = {}
    vectors: dict[int, PhraseVector] = {}
    for passage in stats.passages:
        if id(passage) not in inputs:
            inputs[id(passage)] = ComparisonInputs.build(passage)
    ordered = tuple(inputs[id(p)] for p in stats.passages)

    def vector(index):
        if id(index) not in vectors:
            vectors[id(index)] = PhraseVector.build(index)
        return vectors[id(index)]

    def phrases(rows, view, i, j):
        results = []
        for n, row in zip(config.lengths, array(rows, len(config.lengths)), strict=True):
            table = stats.discovery.at(n, view)
            a, b = vector(table.indexes[i]), vector(table.indexes[j])
            values = _scores(row, a, b, phrase=True, expected=table.shared_count(i, j))
            results.append(PhraseComparison(a, b, *values))
        return tuple(results)

    pairs = []
    rows = array(data["pairs"], size * (size-1) // 2)
    for (i, j), row in zip(combinations(range(size), 2), rows, strict=True):
        record(row, "first second wording content phrases")
        require((integer(row["first"]), integer(row["second"])) == (i, j))
        before, after = ordered[i], ordered[j]
        a, b = before.wording, after.wording
        wording = VocabularyComparison(a, b, *_scores(row["wording"], a, b))
        a, b = before.content, after.content
        content = VocabularyComparison(a, b, *_scores(row["content"], a, b))
        saved = record(row["phrases"], "wording normalised")
        groups = PairPhrases(config, phrases(saved["wording"], "wording", i, j),
                            phrases(saved["normalised"], "normalised", i, j))
        pairs.append(PairwiseComparison(PassagePair(i, j), wording, content, groups))
    return SimilarityReport(ordered, tuple(pairs), metadata)
