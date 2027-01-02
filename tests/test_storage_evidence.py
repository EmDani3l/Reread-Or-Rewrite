"""Result-page queries must work from persisted evidence alone."""

from dataclasses import replace
from unittest import TestCase

from analysis.frequency_comparison import FrequencyQuery
from analysis.ngrams import View
from analysis.passage import LinguisticToken
from analysis.phrase_filters import PhraseQuery
from analysis.serialisation import dumps_result, loads_result, serialise_result
from analysis.similarity_consistency import check_similarity
from analysis.similarity_matrix import METRICS, PHRASE_METRICS
from analysis.structure import align_words

if __package__:
    from .storage_fixtures import TEXTS, completed
    from .test_analysis_pipeline import annotated
else:
    from storage_fixtures import TEXTS, completed
    from test_analysis_pipeline import annotated


def restore(*texts, **kwargs):
    return loads_result(dumps_result(completed(texts, **kwargs)), texts)


class TestStorageEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live = completed()
        cls.saved = loads_result(dumps_result(cls.live), TEXTS)

    def test_duplicate_identity(self):
        a = self.saved
        self.assertIs(a.passages[0], a.passages[2])
        self.assertIs(a.statistics.passages[0], a.statistics.passages[2])
        self.assertIs(a.similarity.inputs[0], a.similarity.inputs[2])
        self.assertIs(a.statistics.discovery.passages[0], a.statistics.passages[0].discovery)
        self.assertIs(a.similarity.inputs[0].wording.source, a.statistics.discovery.passages[0].source)

    def test_duplicate_warnings(self):
        self.assertEqual([w.passage_number for w in self.saved.warnings if w.code == "duplicate"], [3])

    def test_ordered_pairs(self):
        records = serialise_result(self.saved)["similarity"]["pairs"]
        self.assertEqual([(p["first"], p["second"]) for p in records], [(0, 1), (0, 2), (1, 2)])

    def test_matrix_views(self):
        for metric in METRICS:
            self.assertEqual(self.saved.similarity.matrix(metric), self.live.similarity.matrix(metric))

    def test_phrase_matrices(self):
        views: tuple[View, ...] = ("wording", "normalised")
        for view in views:
            for n in self.saved.metadata.config.discovery.lengths:
                for metric in PHRASE_METRICS:
                    self.assertEqual(self.saved.similarity.phrase_matrix(n, view, metric),
                                     self.live.similarity.phrase_matrix(n, view, metric))

    def test_evidence_audit(self):
        check_similarity(self.saved.statistics, self.saved.similarity, evidence=True)

    def test_fractional_score(self):
        value = self.saved.similarity.pair(0, 1).phrases.at(2).jaccard.value
        self.assertEqual(value, 1/3)

    def test_zero_and_missing(self):
        pair = restore("Blue sky.", "Red apple.").similarity.pair(0, 1)
        self.assertEqual(pair.wording.jaccard.value, 0)
        self.assertIsNone(pair.wording.jaccard.reason)
        self.assertIsNone(pair.phrases.at(3).cosine.value)
        self.assertEqual(pair.phrases.at(3).cosine.reason, "no_ngrams_both")

    def test_directional_coverage(self):
        s = restore("Green tea.", "Green tea helps.").similarity
        self.assertEqual(s.pair(0, 1).wording.first_coverage.value, 1)
        self.assertEqual(s.pair(1, 0).wording.first_coverage.value, 2/3)
        self.assertEqual(s.pair(0, 1).phrases.at(3).cosine.reason, "no_ngrams_first")
        self.assertEqual(s.pair(1, 0).phrases.at(3).cosine.reason, "no_ngrams_second")

    def test_word_evidence(self):
        term = self.saved.similarity.pair(0, 1).wording.term("cats")
        self.assertEqual(term.first.spans[0].extract(TEXTS[0]), "Cats")
        self.assertEqual(term.values(), (1, 1))
        self.assertEqual(term.values(10), (10/3, 10/3))
        self.assertEqual(term.values(25), (25/3, 25/3))

    def test_frequency_pages(self):
        query = FrequencyQuery(group="shared", limit=1, offset=1)
        before = self.live.similarity.pair(0, 2)
        after = self.saved.similarity.pair(0, 2)
        self.assertEqual(after.wording.frequencies(query), before.wording.frequencies(query))
        self.assertEqual(after.phrases.at(2).frequencies(query), before.phrases.at(2).frequencies(query))

    def test_overlapping_windows(self):
        result = restore("Red red red red.", "Red red blue.")
        row = result.similarity.pair(0, 1).phrases.at(2).phrase(("red", "red"))
        self.assertEqual(row.values(), (3, 1))
        self.assertEqual(row.first.starts, (0, 1, 2))
        self.assertEqual([s.extract(result.texts[0]) for s in row.first.spans], ["Red red", "red red", "red red"])

    def test_normalised_view(self):
        result = restore("The colour chart.", "The color chart.")
        phrases = result.similarity.pair(0, 1).phrases
        self.assertEqual(phrases.at(2).shared_count, 0)
        self.assertEqual(phrases.at(2, "normalised").shared_count, 2)

    def test_phrase_filters(self):
        query = PhraseQuery(condensed=True, limit=2)
        self.assertEqual(self.live.statistics.discovery.rows(query), self.saved.statistics.discovery.rows(query))

    def test_extended_shared(self):
        core = "green tea is served here every day"
        d = restore(core + " today", core + " tomorrow").statistics.discovery
        match = d.longest_shared(0, 1)
        assert match is not None
        self.assertEqual(match.row.key, tuple(core.split()))
        self.assertEqual(match.row.cells[0].original_forms, (core,))

    def test_extended_within_passage(self):
        core = "green tea is served here every day"
        result = restore(core + ", " + core, "black coffee")
        self.assertIsNotNone(result.statistics.discovery.longest_repeated(0))

    def test_extended_cap(self):
        text = " ".join("term" + str(i) for i in range(55))
        result = restore(text, text)
        match = result.statistics.discovery.longest_shared(0, 1)
        assert match is not None
        self.assertTrue(match.capped)
        self.assertEqual(len(match.row.key), 50)

    def test_predefined_matches(self):
        result = restore("In addition, it works.", "In addition, it helps.")
        entry = result.statistics.passages[0].phrases.fixed.entry("in_addition")
        self.assertEqual(entry.matches[0].span.extract(result.texts[0]), "In addition")
        self.assertTrue(result.statistics.phrase_rows())
        self.assertIs(entry.matches[0], result.statistics.passages[0].phrases.fixed.matches[0])

    def test_sentence_pattern(self):
        text = "It’s not about the quantity of data, it is about the quality of analysis."
        result = restore(text, "A short comparison.")
        match = result.statistics.passages[0].phrases.patterns.matches[0]
        self.assertTrue(match.anchors and match.sections)
        self.assertTrue(all(s.extract(text) for s in (*match.sections, *match.anchors)))
        self.assertTrue(result.statistics.phrase_rows("patterns"))

    def test_punctuation_and_original_forms(self):
        result = restore("We don’t agree, we don't agree.", "We don't agree.")
        row = result.similarity.pair(0, 1).phrases.at(2).phrase(("we", "don't"))
        self.assertEqual(row.first.original_forms, ("We don’t", "we don't"))
        prose = result.statistics.passages[0].punctuation.prose
        self.assertEqual(prose.count("comma"), 1)
        self.assertEqual(prose.rate("comma", 25), 25/6)

    def test_hand_labelled_grammar(self):
        def grammar(text):
            p = annotated(text)
            tags = ("ADJ", "NOUN")
            tokens = tuple(LinguisticToken(w.span, w.wording or "", pos, pos)
                           for w, pos in zip(p.words, tags, strict=True))
            p = replace(p, tokens=tokens)
            return replace(p, alignments=align_words(p))

        result = restore("Green tea.", "Black coffee.", prepare=grammar)
        parts = result.statistics.passages[0].grammar.parts
        self.assertEqual(parts.pos.count("ADJ"), 1)
        self.assertEqual(parts.tokens[0].span.extract(result.texts[0]), "Green")

    def test_mattr_positions(self):
        text = "green tea " * 16
        result = restore(text, "Black coffee.")
        words = result.statistics.passages[0].vocabulary.wording
        self.assertEqual(words.mattr.window_count, 8)
        self.assertEqual(words.window_word_indices(2), tuple(range(2, 27)))

    def test_numerical_occurrences(self):
        if __package__:
            from .phrase_fixtures import prepared
        else:
            from phrase_fixtures import prepared

        def numerical(text):
            p = prepared(text, numbers=("43",))
            return replace(p, spacy_version="test", model_version="test")

        result = restore("Read 43 reports.", "Read 43 books.", prepare=numerical)
        stats = result.statistics.passages[0].numerical
        self.assertEqual(stats.categories.count("digits"), 1)
        self.assertEqual(stats.categories.spans("digits")[0].extract(result.texts[0]), "43")
        self.assertEqual(stats.numerical_word_indices, (1,))
