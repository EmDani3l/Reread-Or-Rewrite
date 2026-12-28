"""Fixed English comparison policy. Independent of the installed model."""

POLICY_VERSION = "en-3.6B-1"

# A curated selection of common grammatical words. Never remove negation.
NEGATIONS = frozenset("""
    no not never none neither nor nothing nobody nowhere without
""".split())

STOP_WORDS = frozenset("""
    a an the this that these those another any some all each every either both
    i me my mine myself we us our ours ourselves you your yours yourself yourselves
    he him his himself she her hers herself it its itself they them their theirs
    themselves who whom whose which what whoever whatever
    am are is was were be being been do does did doing done have has had having
    can could may might must need shall should will would
    and or but if as because although though while since unless whether so than
    of for to from at in into on onto by with about above across after against
    along among around before behind below beneath beside between beyond during
    off out over through under until up upon within
    here there where when how why then also just very too only even well
    again ever still already yet more most less least much many few several
    make made get give go take show see say name part first last
""".split()) - NEGATIONS

_LEXICAL = frozenset({"NOUN", "PROPN", "VERB", "ADJ"})


def keep_term(term: str, pos: str = "") -> bool:
    """Use the POS of this occurrence, including substantive uses of 'will'."""
    return bool(term) and (term not in STOP_WORDS or pos in _LEXICAL)
