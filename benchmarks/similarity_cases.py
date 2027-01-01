"""Reproducible text-only comparisons, retaining the previous twenty workloads."""

from analysis.ngrams import DiscoveryConfig

from .linguistic import settings as previous_settings
from .statistics import scenarios as previous_scenarios


def settings(case: str) -> DiscoveryConfig:
    return DiscoveryConfig(2, 10) if case == "six-maximum-ngram" else previous_settings(case)


def _passage(start: int, sentences: int, *, width: int = 12) -> str:
    # Four alphabetic suffix letters keep every synthetic key distinct and numeric-free.
    def word(i: int) -> str:
        return "item" + "".join(chr(97 + (i // 26**n) % 26) for n in range(3, -1, -1))

    return " ".join(" ".join(word(k) for k in range(i, i + width)) + "."
                    for i in range(start, start + sentences * width, width))


def scenarios() -> dict[str, list[str]]:
    cases = previous_scenarios()
    original = "The quick brown fox jumps over the lazy dog."
    ordered = "The lazy dog jumps over the quick brown fox."
    common = _passage(0, 40)
    unique = [_passage(1000 + i * 1000, 40) for i in range(6)]
    cases.update({
        "identical": [common, common],
        "reordered": [original, ordered],
        "proportional": [common, common + " " + common],
        "partial-overlap": [_passage(0, 60), _passage(360, 60)],
        "frequency-skew": [" ".join(["Green tea."] * a + ["Black coffee."] * b)
                           for a, b in ((99, 1), (1, 99))],
        "empty-content": ["The and of.", "Of the and."],
        "empty-phrases": ["Red, green, blue.", "Blue, red, green."],
        "six-shared": [common + " " + tail for tail in unique],
        "six-disjoint": unique,
        "six-maximum-ngram": [
            _passage(0, 100) + " " + _passage(2000 + 2000 * i, 120) for i in range(6)
        ],
    })
    return cases
