"""Schema 1 leaf records. The reader takes its types only from trusted Python declarations."""

from collections import Counter
from dataclasses import fields, is_dataclass
from functools import cache
from typing import Any, Literal, get_args, get_origin, get_type_hints

from .grammar import GrammaticalToken
from .measures import DistributionStatistics
from .occurrences import OccurrenceTable
from .ngrams import Segment
from .passage import TextSpan
from .phrase_matching import Match, Word
from .storage_json import array, integer, require
from .vocabulary import VocabularyEntry

# The highest-volume records use positional rows. Other records keep named fields.
_COMPACT = {
    Word: "span form sentence paragraph item initial gap number adjective",
    Segment: "start wording normalised",
    GrammaticalToken: "token_index span word_indices sentence_index form lemma pos tag exclusion",
    VocabularyEntry: "term rank word_indices original_forms written_word_count",
}


@cache
def layout(cls: type) -> tuple[tuple[str, Any], ...]:
    annotations = get_type_hints(cls)
    if not is_dataclass(cls):
        raise TypeError("Expected a storage record.")
    names = [f.name for f in fields(cls) if f.init]
    if cls in _COMPACT:
        # Pin the wire order even if fields in a Python declaration move.
        keys = _COMPACT[cls].split()
        require(set(names) == set(keys))
        names = keys
    return tuple((k, annotations[k]) for k in names)


class Writer:
    """One pool per distinct text, in deterministic first-use order."""

    def __init__(self) -> None:
        self.spans: dict[TextSpan, int] = {}
        self.matches: dict[Match, int] = {}

    def pack(self, obj: Any) -> Any:
        cls = type(obj)
        if cls in (int, str, float, bool) or obj is None:
            return obj
        if cls is TextSpan:
            return self.spans.setdefault(obj, len(self.spans))
        if cls is Match:
            return self.matches.setdefault(obj, len(self.matches))
        if cls is tuple:
            return [self.pack(x) for x in obj]
        return self.row(obj)

    def row(self, obj: Any) -> Any:
        cls = type(obj)
        if cls in _COMPACT:
            return [self.pack(getattr(obj, k)) for k, _ in layout(cls)]
        return {k: self.pack(getattr(obj, k)) for k, _ in layout(cls)}

    def finish(self) -> dict:
        matches = [self.row(m) for m in self.matches]
        return {"matches": matches, "spans": [[s.start, s.end] for s in self.spans]}


@cache
def _shape(hint: Any) -> tuple:
    args = get_args(hint)
    if get_origin(hint) is tuple:
        return ("many", args[0]) if args[-1] is Ellipsis else ("tuple", args)
    if get_origin(hint) is Literal:
        return "literal", args
    if len(args) == 2 and type(None) in args:
        return "optional", next(a for a in args if a is not type(None))
    if is_dataclass(hint):
        return "row", hint
    raise TypeError("Unsupported record declaration.")


class Reader:
    def __init__(self) -> None:
        self.word_count = 0
        self.spans: tuple[TextSpan, ...] = ()
        self.matches: tuple[Match, ...] = ()

    def pools(self, data: dict, length: int) -> None:
        spans = []
        for item in array(data["spans"]):
            start, end = array(item, 2)
            spans.append(TextSpan(integer(start, 0, length-1), integer(end, start+1, length)))
        require(len(set(spans)) == len(spans))
        self.spans = tuple(spans)
        self.matches = tuple(self.row(Match, m) for m in array(data["matches"]))

    def unpack(self, hint: Any, data: Any, *, low: int = 0) -> Any:
        if hint is int:
            return integer(data, low)
        if hint is str or hint is bool:
            require(type(data) is hint)
            return data
        if hint is float:
            require(type(data) in (float, int) and data >= 0)
            return data
        if hint is TextSpan:
            return self.spans[integer(data, 0, len(self.spans)-1)]
        if hint is Match:
            return self.matches[integer(data, 0, len(self.matches)-1)]
        kind, args = _shape(hint)
        if kind == "optional":
            return None if data is None else self.unpack(args, data)
        if kind == "literal":
            require(type(data) is str and data in args)
            return data
        if kind == "many":
            return tuple(self.unpack(args, item) for item in array(data))
        if kind == "tuple":
            return tuple(self.unpack(t, v) for t, v in zip(args, array(data, len(args)), strict=True))
        return self.row(args, data)

    def row(self, cls: type, data: Any) -> Any:
        spec = layout(cls)
        if cls in _COMPACT:
            values = array(data, len(spec))
            return cls(**{k: self.unpack(t, v, low=-1 if cls is Word and k in ("sentence", "paragraph") else 0)
                          for (k, t), v in zip(spec, values, strict=True)})
        require(type(data) is dict and len(data) == len(spec))
        result = cls(**{k: self.unpack(t, data[k]) for k, t in spec})
        if isinstance(result, OccurrenceTable):
            require(result.word_count == self.word_count and len(dict(result.rows)) == len(result.rows))
            require(result.total == sum(len(spans) for _, spans in result.rows))
            require(all(spans for _, spans in result.rows))
        elif isinstance(result, DistributionStatistics):
            require(tuple(sorted(Counter(result.values).items())) == result.frequencies)
            require(result.minimum == min(result.values, default=None)
                    and result.maximum == max(result.values, default=None))
            require(all((v is not None) == bool(result.values)
                        for v in (result.mean, result.median, result.standard_deviation)))
        return result
