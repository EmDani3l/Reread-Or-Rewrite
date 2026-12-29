"""Editable English word groups. Hits are evidence of usage, not intent."""

from dataclasses import dataclass

from .grammar import GrammaticalToken, PartsOfSpeech
from .occurrences import OccurrenceTable, occurrence_table
from .passage import ProcessedPassage, TextSpan

_PERSON = {
    "first_singular": "i me my mine myself",
    "first_plural": "we us our ours ourselves",
    "second": "you your yours yourself yourselves",
    "third_singular": "he him his himself she her hers herself it its itself",
    "third_number_unspecified": "they them their theirs themself themselves",
}
_PERSON_BY_FORM = {w: name for name, words in _PERSON.items() for w in words.split()}
_POSSESSIVES = frozenset("my our your his her its their".split())
_DEMONSTRATIVES = frozenset("this these that those".split())
_WH = frozenset("who whom whose what which".split())
_INDEFINITE = frozenset(
    "anybody anyone anything everybody everyone everything nobody nothing somebody "
    "someone something none either neither both few many several all each some".split()
)

LINKING_WORDS = {
    "addition": "also furthermore moreover additionally",
    "contrast": "however nevertheless nonetheless conversely",
    "consequence": "therefore consequently thus hence",
    "sequence": "firstly secondly thirdly subsequently finally",
    "emphasis": "indeed particularly especially",
    "comparison": "similarly likewise",
    "conclusion": "ultimately overall",
}
_LINK = {w: name for name, words in LINKING_WORDS.items() for w in words.split()}
_CONTEXT = frozenset("since while as yet then still instead".split())
_MODALS = frozenset("can could may might must shall should will would ought need dare".split())
_CONTRACTED = {"ca": "can", "wo": "will", "sha": "shall", "'ll": "will", "'d": "would"}

# Multiple dimensions can legitimately refer to the same token.
STYLE_WORDS = {
    "possibility": "perhaps possibly potentially arguably maybe conceivably",
    "probability": "probably likely presumably apparently",
    "certainty": "certainly definitely clearly undoubtedly surely unquestionably",
    "intensifier": "very extremely highly particularly incredibly especially really absolutely",
    "mitigator": "somewhat slightly relatively fairly rather moderately",
}
_STYLE = {word: tuple(k for k, values in STYLE_WORDS.items() if word in values.split())
          for words in STYLE_WORDS.values() for word in words.split()}


@dataclass(frozen=True)
class WordGroupStatistics:
    personal_references: OccurrenceTable
    personal_pronouns: OccurrenceTable
    pronoun_types: OccurrenceTable
    conjunctions: OccurrenceTable
    linking: OccurrenceTable
    linking_forms: OccurrenceTable
    modals: OccurrenceTable
    style: OccurrenceTable

    def personal_share(self, person: str) -> float | None:
        """Share of classified personal pronouns alone, excluding possessive determiners."""
        return self.personal_pronouns.share(person)


def _reference(t: GrammaticalToken) -> tuple[str | None, str | None]:
    possessive = t.form in _POSSESSIVES and (t.tag == "PRP$" or t.pos == "DET")
    if t.pos != "PRON" and not possessive:
        return None, None
    person = _PERSON_BY_FORM.get(t.form)
    if person is not None:
        if possessive:
            return person, "possessive_determiner"
        if t.form.endswith(("self", "selves")):
            return person, "reflexive"
        return person, "personal"
    if t.pos == "PRON":
        if t.form in _DEMONSTRATIVES:
            return None, "demonstrative"
        if t.form in _WH:
            return None, "wh_ambiguous"
        if t.form in _INDEFINITE:
            return None, "indefinite"
        return None, "other"
    return None, None


def _modal(t: GrammaticalToken) -> str | None:
    if t.pos not in {"AUX", "VERB"} or t.tag != "MD":
        return None
    if t.form in _MODALS:
        return t.form
    if t.form in _CONTRACTED:
        return _CONTRACTED[t.form]
    return t.lemma if t.lemma in _MODALS else None


def calculate_groups(p: ProcessedPassage, parts: PartsOfSpeech) -> WordGroupStatistics:
    references = []
    personal = []
    types = []
    conjunctions = []
    links = []
    link_forms = []
    modals = []
    style: list[tuple[str, TextSpan]] = []
    first_seen: set[int] = set()
    for t in parts.tokens:
        if t.exclusion is not None:
            continue
        word, span = t.form, t.span
        sentence = t.sentence_index
        person, kind = _reference(t)
        if person is not None:
            references.append((person, span))
            if kind != "possessive_determiner":
                personal.append((person, span))
        if kind:
            # Without dependency labels, keep embedded wh-forms ambiguous.
            if kind == "wh_ambiguous" and sentence is not None and sentence not in first_seen:
                tail = p.sentences[sentence].extract(p.original_text).rstrip(" \t\r\n’”\"')]}")
                if tail.endswith("?"):
                    kind = "interrogative"
            types.append((kind, span))
        if sentence is not None:
            first_seen.add(sentence)

        if t.pos in {"CCONJ", "SCONJ"}:
            conjunctions.append((word, span))
        link = _LINK.get(word) if t.pos == "ADV" else None
        if word in _CONTEXT and t.pos in {"ADV", "SCONJ", "CCONJ", "ADP"}:
            link = "context_dependent"
        if link:
            links.append((link, span))
            link_forms.append((word, span))

        modal = _modal(t)
        if modal:
            modals.append((modal, span))
        if t.pos == "ADV" or (t.pos == "ADJ" and word == "likely"):
            style.extend((group, span) for group in _STYLE.get(word, ()))
        if word in {"not", "n't", "no", "never"} and t.pos in {"PART", "ADV", "DET", "INTJ"}:
            style.append(("negation", span))

    n = p.word_count
    return WordGroupStatistics(
        personal_references=occurrence_table(references, n),
        personal_pronouns=occurrence_table(personal, n),
        pronoun_types=occurrence_table(types, n),
        conjunctions=occurrence_table(conjunctions, n),
        linking=occurrence_table(links, n),
        linking_forms=occurrence_table(link_forms, n),
        modals=occurrence_table(modals, n),
        style=occurrence_table(style, n),
    )
