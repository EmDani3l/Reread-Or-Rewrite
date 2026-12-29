"""Versioned English fixed expressions. A row holds one family and its aliases."""

from dataclasses import dataclass

PHRASE_VERSION = "1.0.0"


@dataclass(frozen=True)
class PhraseRule:
    key: str
    category: str
    label: str
    variants: tuple[str, ...]


# The first spelling determines the stable key. Append aliases with a vertical bar.
_GROUPS = {
    "addition": (
        "in addition", "in addition to", "as well as", "on top of that",
        "what is more|what's more", "another important aspect", "building on this",
        "along with", "coupled with",
    ),
    "contrast": (
        "on the other hand", "in contrast", "by contrast", "rather than", "instead of",
        "as opposed to", "even though", "despite the fact that", "in spite of",
        "that being said", "having said that", "at the same time",
    ),
    "consequence": (
        "as a result", "as a consequence", "due to", "due to the fact that", "owing to",
        "because of", "for this reason", "this leads to", "this results in", "in response to",
    ),
    "examples": (
        "for example", "for instance", "such as", "in other words", "to put it simply",
        "to illustrate", "more specifically", "in particular", "that is to say",
    ),
    "sequence": (
        "first of all", "first and foremost", "to begin with", "in the first place",
        "following this", "moving forward", "last but not least", "in the meantime",
    ),
    "conclusion": (
        "in conclusion", "to conclude", "in summary", "to summarise|to summarize",
        "to sum up", "all in all", "in short", "taking everything into account",
        "all things considered", "at the end of the day",
    ),
    "emphasis": (
        "it is important to note|it's important to note", "it is worth noting|it's worth noting",
        "it should be noted", "it is essential to|it's essential to",
        "it is crucial to|it's crucial to", "it is imperative that|it's imperative that",
        "of particular importance", "a key aspect of", "a crucial role in",
        "plays a significant role", "cannot be overstated|can't be overstated",
    ),
    "qualification": (
        "it could be argued", "it can be argued", "it is possible that|it's possible that",
        "it is likely that|it's likely that", "it appears that", "it seems that",
        "to some extent", "to a certain extent", "in many cases", "generally speaking",
        "as far as", "for the most part", "may be considered",
    ),
    "opinion": (
        "i think", "i believe", "i feel", "in my opinion", "from my perspective",
        "from my point of view", "as far as i know", "in my experience",
        "i would argue|i'd argue", "i would like to|i'd like to",
    ),
    "academic": (
        "in terms of", "with respect to", "with regard to", "in relation to",
        "in the context of", "in accordance with", "based on the findings",
        "the results indicate", "the findings suggest", "previous research has shown",
        "the purpose of this", "the extent to which", "in order to",
    ),
    "framing": (
        "in today's world", "in today's increasingly", "in today's rapidly", "in recent years",
        "in the modern world", "in an era of", "in an increasingly", "in the realm of",
        "in the ever-evolving", "in a world where", "when it comes to", "at its core",
        "at the heart of",
    ),
    "rhetorical": (
        "the question is", "the reality is", "the truth is", "the fact is",
        "here's the thing|here is the thing", "let's take a look|let us take a look",
        "let's explore|let us explore", "let's dive into|let us dive into",
        "imagine a world", "think about it", "what if", "you might be wondering",
        "but what does this mean",
    ),
}


def _rule(category: str, row: str) -> PhraseRule:
    variants = tuple(row.split("|"))
    label = variants[0]
    return PhraseRule(label.replace("'", "").replace("-", "_").replace(" ", "_"),
                      category, label, variants)


PHRASES = tuple(_rule(category, row) for category, rows in _GROUPS.items() for row in rows)
