"""Synthetic Phase 5 workloads. Keep the Phase 4 inputs unchanged for comparison."""

from analysis.ngrams import DiscoveryConfig


def settings(case: str) -> DiscoveryConfig:
    return DiscoveryConfig(2, 10) if case == "maximum-ngram" else DiscoveryConfig()


def _copies(sentence: str, count: int = 32) -> list[str]:
    body = " ".join([sentence] * count)
    return [f"{prefix}. {body}" for prefix in ("Draft", "Revision")]


def scenarios() -> dict[str, list[str]]:
    shared = "We reviewed the evidence and published our findings."
    long_sentence = " ".join(["the team carefully reviewed each new proposal"] * 9) + "."
    return {
        "grammar": _copies("Although the report was unusually long, the experienced reviewers "
                           "carefully compared its strongest claims with earlier results."),
        "phrases": _copies("In addition, it is important to note that we agree. "
                           "For example, we approved the proposal as a result."),
        "patterns": _copies("It's not about working harder. It's about working smarter. "
                            "Rather than increasing costs, we reduced waste."),
        "shared": [" ".join([prefix + ".", *([shared] * 45)]) for prefix in
                   ("Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot")],
        "disjoint": [" ".join([sentence] * 60) for sentence in
                     ("Bright stars light distant skies.", "Small boats cross quiet lakes.",
                      "Skilled bakers prepare fresh bread.")],
        "extended": _copies(long_sentence, 8),
        "overlap": _copies(" ".join(["red blue red"] * 12) + ".", 20),
        # Each sentence stays long enough to reach the extended cap many times.
        "dense-repetition": _copies(" ".join(["echo"] * 200) + ".", 15),
        "maximum-ngram": _copies("The creative team analysed different colours and "
                                 "compared several carefully selected designs today.", 50),
        "mixed": _copies("In addition, we analysed 2.5 million records on 2024-03-12. "
                         "We don't agree about the colour. Rather than guessing, we checked twice. "
                         "Read https://example.org for details."),
    }
