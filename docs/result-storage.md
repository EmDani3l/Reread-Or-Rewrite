# Saving and reopening a comparison

Schema 1 stores measurements, unrounded scores, warnings and evidence for a
completed [comparison](analysis-pipeline.md). The caller retains the ordered
original strings separately. In Django, save the dictionary and the passage
records in one transaction. Keep run ownership, names, notes and categories
in the application. Treat the whole snapshot as private. Indexed words,
original spellings and punctuation can reveal the contents of a passage.

## Using the API

```python
from analysis.pipeline import safe_compare
from analysis.serialisation import (
    serialise_result, deserialise_result, dumps_result, loads_result,
)

texts = ["Cats chase mice.", "Cats chase birds.", "Cats chase mice."]
outcome = safe_compare(texts)

if outcome.result is not None:
    # Use the dictionary directly with a JSONField.
    data = serialise_result(outcome.result)
    saved = deserialise_result(data, texts)
    print(saved.similarity.matrix("wording_jaccard").percentages)

    # For UTF-8 text files or transfer, use the string interface.
    payload = dumps_result(outcome.result)
    reopened = loads_result(payload, texts)
    pair = reopened.similarity.pair(0, 1)
    print(pair.wording.jaccard.value)  # 0.5
    print(pair.wording.term("cats").values(25))
    hit = pair.phrases.at(2).phrase(("cats", "chase"))
    print(hit.first.spans[0].extract(reopened.texts[0]))  # Cats chase
```

Both writers accept an AnalysisResult or StoredAnalysisResult. Pass the
completed result inside an outcome. Failed and invalid comparisons have no
result to persist. A missing individual metric is valid and keeps its reason.
The dictionary uses only JSON types and is independent of the live objects.
The text writer emits compact Unicode JSON with sorted object keys.

Both readers return an immutable StoredAnalysisResult. They rebuild lookups
and bind evidence to the supplied originals without calling spaCy, tokenising,
discovering phrases or calculating similarity again. They load a saved snapshot
in a fresh interpreter without Django or the English model.

| Saved result interface | Use |
| --- | --- |
| `texts`, `passages` | Exact ordered originals, word spans, sentences and paragraphs |
| `statistics.passages` | Measurements, term frequencies, formatting, grammar and matches |
| `statistics.phrase_rows()` | Stored catalogue labels and per-passage counts |
| `statistics.discovery` | N-gram queries, occurrence locations and extended matches |
| `similarity` | Pairs in either direction, matrices, frequencies and evidence pages |
| `metadata`, `analysis_version`, `schema_version` | Recorded settings, component versions and format |
| `warnings` | Original issues including duplicate-position warnings |
| `passage_count`, `unique_passage_count`, `pair_count` | Submitted, unique and pair totals |
| `total_word_count`, `total_character_count` | Totals including repeated positions |

The saved view omits model objects and temporary preprocessing data. Build
display rates from saved counts and denominators. Round only for display.
A duplicate is a new submission to the current engine. Simply opening a run
must never create a new comparison.

## Schema 1

| JSON member | Representation |
| --- | --- |
| schema_version | Integer reader identifier, initially 1 |
| analysis_version | Version string from the completed run |
| metadata | Preprocessing, model, spaCy, linguistic, punctuation, statistics, catalogue, pattern and similarity versions plus extended match bounds |
| configuration | Validation limits, MATTR window size, minimum and maximum n-gram lengths |
| summary | Five integer totals from the result |
| passages | Ordered positions, character counts, SHA-256 of the exact UTF-8 text and references into statistics |
| statistics | One entry per distinct original in first-use order, with evidence, measurements and indexes |
| phrase_discovery | Comparison counts and extended matches including within-passage and capped pairs |
| similarity.pairs | Each pair once, in ascending index order, with vocabulary and phrase views |
| warnings | Code, message and optional one-based passage number |

Source matching is sensitive to case, Unicode code points, whitespace and line
endings. Retrieve the exact strings that were analysed. The fingerprint detects
accidental mismatches. It does not authenticate a record. Restrict access to
both records and supply data from the same authorised run.

Passage, word, sentence, paragraph and pool indices start at zero. A span is
a half-open pair of Python Unicode character offsets. JavaScript consumers
must convert offsets to UTF-16 units where necessary. Each distinct passage
has one span table. Predefined matches and patterns refer to those spans,
and both summary and family rows refer to one match table.

The following high-volume records use arrays in the given order. Other
measurement records use named fields. Tuples are represented as arrays.

| Record | Fields in order |
| --- | --- |
| Word | span reference, form, sentence, paragraph, list item, initial, separator, number flag, adjective flag |
| Segment | starting word, wording keys, normalised keys |
| Grammatical token | token index, span reference, word indices, sentence index, form, lemma, part of speech, tag, exclusion |
| Vocabulary entry | term, rank, word indices, original form counts, written word count |

For each configured length, a phrase index stores one ordered group of start
positions per key. The first start identifies the key in the stored segment
and the other starts must match it. Identical views can share the wording
index through a null normalised entry. The reader restores immutable mappings
and frequency magnitudes for queries. Extended matches retain their actual
word keys, starts, pairs and truncation flags. Scores keep the original finite
fraction or JSON null and a reason. Rates, reversed pairs, matrices and pages
are generated on demand.

## Compatibility and failures

The schema number evolves independently of the analysis version. Compatible
historical component versions and catalogue labels survive round trips.
When changing a field name, type, array order or meaning, retain a reader
for the old layout and add a new schema version. Preserve the old measurement
declarations or supply explicit adapters before changing the live types.

| Exception | Caller action |
| --- | --- |
| SerialisationError | Keep the editable input and abort the save |
| SourceMismatchError | Check the ordered passage records and exact text |
| UnsupportedSchemaError | Use a reader supporting that version |
| DeserialisationError | Report a damaged or unreadable comparison |

The two specialised read errors inherit from DeserialisationError. Keep the
original records unchanged on failure. Never silently reanalyse them.

Schema 1 rejects duplicate JSON keys, non-finite numbers, invalid references,
malformed pairs and inconsistent structural counts. These checks do not prove
that arbitrary measurements were originally calculated correctly. The reader
assumes storage controlled by the application. No class name is loaded from
a record. The provisional JSON bounds are 128 MiB of UTF-8, depth 40 and
12 million nodes including keys. Integer fields fit the exact JavaScript
integer range. These are storage safeguards, independent of input text limits.
The decoder checks string size before parsing and validates the resulting tree
before constructing the record objects.

Run `python -m unittest discover -s tests` from the repository root with the
English model installed. Storage size, compression and timing benchmarks are
planned for Phase 7D.
