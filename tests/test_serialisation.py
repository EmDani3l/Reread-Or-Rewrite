"""Round trips through both the JSON string and JSONField dictionary interfaces."""

import json
from dataclasses import FrozenInstanceError, replace
from random import Random
from typing import Any
from unittest import TestCase
from unittest.mock import patch

from analysis.analysis_config import AnalysisConfig
from analysis.ngrams import DiscoveryConfig
from analysis.pipeline import safe_compare
from analysis.serialisation import (
    SCHEMA_VERSION, SerialisationError, StoredAnalysisResult, deserialise_result,
    dumps_result, loads_result, serialise_result,
)
from analysis.validation import ValidationLimits

if __package__:
    from .storage_fixtures import TEXTS, completed
else:
    from storage_fixtures import TEXTS, completed


class TestSerialisation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = completed()
        cls.payload = dumps_result(cls.original)

    def round_trip(self, texts, config=AnalysisConfig()):
        result = completed(texts, config=config)
        raw = dumps_result(result)
        restored = loads_result(raw, texts)
        self.assertEqual(restored.statistics.passages, result.statistics.passages)
        self.assertEqual(restored.statistics.discovery, result.statistics.discovery)
        self.assertEqual(restored.similarity, result.similarity)
        self.assertEqual(restored.warnings, result.preprocessing.warnings)
        self.assertEqual(restored.texts, tuple(texts))
        self.assertEqual(restored.metadata.config, config)
        self.assertEqual(dumps_result(restored), raw)
        return restored

    def test_json_primitives(self):
        data = serialise_result(self.original)
        self.assertEqual(json.loads(json.dumps(data, allow_nan=False)), data)
        self.assertEqual(data["schema_version"], SCHEMA_VERSION)
        self.assertEqual(data["summary"], {"passage_count": 3, "unique_passage_count": 2,
                                           "pair_count": 3, "total_word_count": 9,
                                           "total_character_count": sum(map(len, TEXTS))})

    def test_jsonfield(self):
        data = json.loads(self.payload)
        result = deserialise_result(data, list(TEXTS))
        self.assertIsInstance(result, StoredAnalysisResult)
        self.assertEqual(serialise_result(result), data)

    def test_text_order_and_counts(self):
        result = self.round_trip(TEXTS)
        self.assertEqual(result.texts, TEXTS)
        self.assertEqual((result.passage_count, result.unique_passage_count, result.pair_count), (3, 2, 3))
        self.assertEqual(result.total_word_count, 9)

    def test_deterministic(self):
        self.assertEqual(dumps_result(completed()), self.payload)
        self.assertEqual(self.payload, dumps_result(self.original))

    def test_dictionary_is_detached(self):
        data = serialise_result(self.original)
        data["statistics"].clear()
        self.assertEqual(dumps_result(self.original), self.payload)

    def test_reconstructed_data_detached(self):
        data = json.loads(self.payload)
        texts = list(TEXTS)
        restored = deserialise_result(data, texts)
        texts.clear()
        data["statistics"][0]["evidence"]["spans"][0][0] = 4
        data["similarity"].clear()
        self.assertEqual(dumps_result(restored), self.payload)

    def test_immutable(self):
        result = loads_result(self.payload, TEXTS)
        with self.assertRaises(FrozenInstanceError):
            setattr(result, "passages", ())
        with self.assertRaises(FrozenInstanceError):
            setattr(result.metadata, "analysis_version", "new")
        keys: Any = result.statistics.discovery.at(2).masks
        with self.assertRaises(TypeError):
            keys[("cats", "chase")] = 7

    def test_no_whole_original_field(self):
        self.assertNotIn('"original_text"', self.payload)
        self.assertNotIn(TEXTS[0], self.payload)
        self.assertNotIn(TEXTS[0], repr(loads_result(self.payload, TEXTS)))

    def test_metadata(self):
        restored = loads_result(self.payload, TEXTS)
        current = self.original.metadata
        self.assertEqual(restored.analysis_version, current.analysis_version)
        self.assertEqual(restored.metadata.preprocessing, current.preprocessing)
        self.assertEqual(restored.metadata.statistics, current.statistics)
        self.assertEqual(restored.metadata.similarity, current.similarity)
        self.assertIs(restored.similarity.metadata.statistics, restored.statistics.metadata)

    def test_historical_versions(self):
        data = json.loads(self.payload)
        data["analysis_version"] = "0.8.0"
        for key in ("statistics_version", "spacy_version", "similarity_version", "preprocessing_version"):
            data["metadata"][key] = "0.7.0"
        result = deserialise_result(data, TEXTS)
        self.assertEqual(result.analysis_version, "0.8.0")
        self.assertEqual(result.metadata.statistics_version, "0.7.0")
        self.assertEqual(result.metadata.similarity_version, "0.7.0")
        self.assertEqual(result.metadata.preprocessing_version, "0.7.0")
        self.assertEqual(serialise_result(result), data)

    def test_historical_catalogue(self):
        data = json.loads(self.payload)
        data["metadata"]["phrase_version"] = "old"
        for passage in data["statistics"]:
            phrases = passage["measurements"]["phrases"]
            phrases["phrase_version"] = "old"
            phrases["fixed"]["entries"][0]["label"] = "Historical label"
        result = deserialise_result(data, TEXTS)
        self.assertEqual(result.statistics.phrase_rows(include_unused=True)[0].label, "Historical label")

    def test_completed_results_only(self):
        invalid: tuple[Any, ...] = (None, {}, safe_compare(["", "hello"]), "text", self.original.statistics)
        for item in invalid:
            with self.assertRaises(SerialisationError):
                serialise_result(item)
            with self.assertRaises(SerialisationError):
                dumps_result(item)

    def test_failed_processing_cannot_be_saved(self):
        with patch("analysis.run._prepare", side_effect=RuntimeError()):
            failed: Any = safe_compare(TEXTS)
        self.assertTrue(failed.has_failure)
        with self.assertRaises(SerialisationError):
            serialise_result(failed)

    def test_invalid_float_on_write(self):
        bad = replace(self.original.similarity.pairs[0].wording.jaccard)
        object.__setattr__(bad, "value", float("nan"))
        r = completed()
        object.__setattr__(r.similarity.pairs[0].wording, "jaccard", bad)
        with self.assertRaises(SerialisationError):
            serialise_result(r)

    def test_custom_settings(self):
        config = AnalysisConfig(limits=ValidationLimits(max_passages=3, short_word_count=3),
                                window_size=2, discovery=DiscoveryConfig(3, 8))
        self.round_trip(TEXTS, config)

    def test_single_ngram_length(self):
        self.round_trip(TEXTS, AnalysisConfig(discovery=DiscoveryConfig(10, 10)))

    def test_unicode_and_spacing(self):
        texts = ["  Café 🙂\tnaïve — colour!  ", "We don’t agree.\r\nWe don't agree."]
        self.round_trip(texts)
        self.assertIn("é", dumps_result(completed(texts)))

    def test_zero_content(self):
        self.round_trip(("the and of", "of the and"))

    def test_unavailable_vocabulary(self):
        result = self.round_trip(("https://example.org", "We drink tea."))
        self.assertEqual(result.similarity.pair(0, 1).wording.jaccard.reason, "no_vocabulary_first")

    def test_six_duplicates(self):
        result = self.round_trip(["Green tea helps."]*6)
        self.assertEqual(result.pair_count, 15)
        self.assertEqual(len(serialise_result(result)["statistics"]), 1)

    def test_generated_runs(self):
        random = Random(7100)
        pool = "green tea water milk coffee blue black".split()
        for size in range(2, 7):
            texts = [" ".join(random.choices(pool, k=16)) for _ in range(size)]
            with self.subTest(size=size):
                self.round_trip(texts, AnalysisConfig(window_size=4, discovery=DiscoveryConfig(2, 10)))

    def test_no_analysis_during_read(self):
        with (patch("analysis.pipeline.prepare_run", side_effect=AssertionError()),
              patch("analysis.run._prepare", side_effect=AssertionError()),
              patch("analysis.pipeline.calculate_run_statistics", side_effect=AssertionError()),
              patch("analysis.pipeline.calculate_similarity", side_effect=AssertionError()),
              patch("analysis.phrase_discovery.extended_matches", side_effect=AssertionError()),
              patch("analysis.ngram_statistics._index", side_effect=AssertionError()),
              patch("analysis.similarity.compare_vocabulary", side_effect=AssertionError()),
              patch("analysis.phrase_similarity._compare", side_effect=AssertionError())):
            restored = loads_result(self.payload, TEXTS)
            self.assertEqual(restored.similarity.matrix("wording_jaccard").cell(0, 1).value, 0.5)
            self.assertTrue(restored.similarity.pair(0, 1).wording.evidence())

    def test_read_fresh_interpreter(self):
        import subprocess
        import sys
        from pathlib import Path

        program = """
import json, sys
from analysis.serialisation import loads_result
raw, texts = json.load(sys.stdin)
r = loads_result(raw, texts)
assert 'spacy' not in sys.modules and 'django' not in sys.modules
print(r.similarity.pair(0, 1).wording.jaccard.value)
"""
        process = subprocess.run([sys.executable, "-B", "-S", "-c", program],
                                 cwd=Path(__file__).resolve().parents[1],
                                 input=json.dumps([self.payload, TEXTS]), capture_output=True,
                                 text=True, check=True)
        self.assertEqual(process.stdout.strip(), "0.5")

    def test_json_key_order_independent(self):
        data = json.loads(self.payload, object_pairs_hook=lambda pairs: dict(reversed(pairs)))
        restored = deserialise_result(data, TEXTS)
        self.assertEqual(dumps_result(restored), self.payload)

    def test_display_changes_do_not_mutate_record(self):
        result = loads_result(self.payload, TEXTS)
        from analysis.measures import FrequencyUnit
        units: tuple[FrequencyUnit, ...] = (10, 25)
        for unit in units:
            result.similarity.pair(1, 0).wording.term("cats").values(unit)
        result.similarity.phrase_matrix(3)
        result.statistics.phrase_rows(include_unused=True)
        self.assertEqual(dumps_result(result), self.payload)
