"""Corrupted snapshots must fail closed without logging or recomputing inputs."""

import json
from unittest import TestCase
from unittest.mock import patch

from analysis.serialisation import (
    DeserialisationError, SerialisationError, SourceMismatchError, UnsupportedSchemaError,
    deserialise_result, dumps_result, loads_result, serialise_result,
)

if __package__:
    from .storage_fixtures import TEXTS, completed
else:
    from storage_fixtures import TEXTS, completed


class TestStorageValidation(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = dumps_result(completed())

    def setUp(self):
        self.data = json.loads(self.raw)
        self.first = self.data["statistics"][0]
        self.evidence = self.first["evidence"]
        self.measurements = self.first["measurements"]
        self.pairs = self.data["similarity"]["pairs"]

    def reject(self):
        with self.assertRaises(DeserialisationError):
            deserialise_result(self.data, TEXTS)

    def test_invalid_json(self):
        for raw in ('{"a":', "[]", "false", "null", "not json", self.raw + "more"):
            with self.subTest(raw=raw[:12]), self.assertRaises(DeserialisationError):
                loads_result(raw, TEXTS)

    def test_duplicate_json_key(self):
        with self.assertRaises(DeserialisationError):
            loads_result('{"schema_version":1,' + self.raw[1:], TEXTS)

    def test_non_finite_json(self):
        for value in ("NaN", "Infinity", "-Infinity", "1e800"):
            raw = self.raw.replace('"value":0.5', '"value":' + value, 1)
            self.assertNotEqual(raw, self.raw)
            with self.assertRaises(DeserialisationError):
                loads_result(raw, TEXTS)

    def test_dictionary_non_finite(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            self.pairs[0]["wording"]["jaccard"]["value"] = value
            self.reject()

    def test_non_json_containers(self):
        for item in ((), set(), b"text", object(), {2: "text"}):
            self.data["warnings"] = item
            self.reject()

    def test_cycle(self):
        self.data["warnings"] = [self.data]
        self.reject()

    def test_nesting_limit(self):
        for _ in range(45):
            self.data["warnings"] = [self.data["warnings"]]
        self.reject()

    def test_bounds_on_both_interfaces(self):
        with patch("analysis.storage_json.MAX_BYTES", 200):
            self.reject()
            with self.assertRaises(DeserialisationError):
                loads_result(self.raw, TEXTS)
            with self.assertRaises(SerialisationError):
                serialise_result(completed())

    def test_node_limit(self):
        with patch("analysis.storage_json.MAX_NODES", 12):
            self.reject()

    def test_unknown_schema(self):
        self.data["schema_version"] = 99
        with self.assertRaises(UnsupportedSchemaError):
            deserialise_result(self.data, TEXTS)

    def test_schema_type(self):
        for value in (True, "1", None, 1.0, -1):
            self.data["schema_version"] = value
            self.reject()

    def test_missing_section(self):
        for key in list(self.data):
            value = self.data.pop(key)
            with self.subTest(key=key):
                self.reject()
            self.data[key] = value

    def test_extra_fields(self):
        self.measurements["lengths"]["extra"] = None
        self.reject()

    def test_missing_component_version(self):
        self.data["metadata"]["model_version"] = " "
        self.reject()

    def test_config_types(self):
        self.data["configuration"]["window_size"] = True
        self.reject()

    def test_inconsistent_ngram_range(self):
        self.data["configuration"]["discovery"]["max_n"] = 9
        self.reject()

    def test_mismatched_sources(self):
        for sources in (TEXTS[1:], [None, *TEXTS[1:]], [TEXTS[0].lower(), *TEXTS[1:]],
                        [TEXTS[1], TEXTS[0], TEXTS[2]], [*TEXTS, TEXTS[0]], "abc"):
            with self.assertRaises(SourceMismatchError):
                deserialise_result(self.data, sources)

    def test_changed_same_length_unicode(self):
        texts = ("We don’t agree.", "Green tea.")
        saved = dumps_result(completed(texts))
        with self.assertRaises(SourceMismatchError):
            loads_result(saved, ["We don't agree.", texts[1]])

    def test_changed_digest(self):
        self.data["passages"][1]["sha256"] = "0"*64
        with self.assertRaises(SourceMismatchError):
            deserialise_result(self.data, TEXTS)

    def test_invalid_reference(self):
        for value in (0, -1, True, 3):
            self.data["passages"][1]["statistics_ref"] = value
            self.reject()

    def test_duplicate_position(self):
        self.data["passages"][2]["position"] = 1
        self.reject()

    def test_unused_statistics(self):
        self.data["statistics"].append(self.first)
        self.reject()

    def test_invalid_summary(self):
        for key in self.data["summary"]:
            self.data["summary"][key] += 1
            self.reject()
            self.data["summary"][key] -= 1

    def test_span_bounds(self):
        for value in ([-1, 2], [1, 1], [5, 2], [0, 100], [False, 4], [0, 1, 2]):
            self.evidence["spans"][0] = value
            self.reject()

    def test_missing_span(self):
        self.evidence["words"][0][0] = 99999
        self.reject()

    def test_negative_occurrences(self):
        self.measurements["punctuation"]["prose"]["total"] = -1
        self.reject()

    def test_occurrence_total(self):
        self.measurements["punctuation"]["prose"]["total"] += 1
        self.reject()

    def test_vocabulary_position(self):
        self.measurements["vocabulary"]["wording"]["entries"][0][2] = [999]
        self.reject()

    def test_invalid_posting(self):
        self.first["indexes"]["wording"][0][0][0] = 2
        self.reject()

    def test_missing_posting(self):
        self.first["indexes"]["wording"][0].pop()
        self.reject()

    def test_mismatched_shared_counts(self):
        self.data["phrase_discovery"]["wording"][0]["pair_counts"][0][1] += 1
        self.reject()

    def test_invalid_extended_reference(self):
        text = "A green tree stood beside the road."
        data = serialise_result(completed([text, text]))
        data["phrase_discovery"]["extended"][0]["starts"][1] = [999]
        with self.assertRaises(DeserialisationError):
            deserialise_result(data, [text, text])

    def test_bad_warning_position(self):
        self.data["warnings"][0]["passage_number"] = 0
        self.reject()

    def test_duplicate_pair(self):
        self.pairs[1] = self.pairs[0]
        self.reject()

    def test_missing_pair(self):
        self.pairs.pop()
        self.reject()

    def test_reversed_pair(self):
        self.pairs[0].update(first=1, second=0)
        self.reject()

    def test_score_range_and_type(self):
        for value in (True, -0.01, 1.01, "0.5", None):
            self.pairs[0]["wording"]["jaccard"]["value"] = value
            self.reject()

    def test_available_with_reason(self):
        self.pairs[0]["wording"]["jaccard"]["reason"] = "no_vocabulary_both"
        self.reject()

    def test_missing_reason(self):
        self.pairs[0]["phrases"]["wording"][-1]["cosine"]["reason"] = None
        self.reject()

    def test_wrong_reason_direction(self):
        self.pairs[0]["phrases"]["wording"][-1]["cosine"]["reason"] = "no_ngrams_first"
        self.reject()

    def test_errors_exclude_input(self):
        with patch("analysis.pipeline.prepare_run", side_effect=AssertionError()):
            with self.assertRaises(DeserialisationError) as raised:
                loads_result('{"private phrase":', TEXTS)
        self.assertNotIn("private phrase", str(raised.exception))

    def test_inconsistent_coverage(self):
        self.pairs[0]["wording"]["first_coverage"]["value"] = 0.25
        self.reject()

    def test_count_disagrees_with_word_positions(self):
        self.evidence["words"][0][2] = -1
        self.reject()

    def test_unexpected_record_member(self):
        self.measurements["grammar"]["parts"]["__class__"] = "UnknownRecord"
        self.reject()
