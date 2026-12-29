"""Validate the catalogue at compilation time and exercise every registered literal."""

from dataclasses import replace
from unittest import TestCase

from analysis.pattern_definitions import PATTERNS, PatternRule
from analysis.phrase_definitions import PHRASES, PhraseRule
from analysis.phrases import match_phrases, validate_phrases
from analysis.sentence_patterns import validate_patterns

if __package__:
    from .phrase_fixtures import stream
else:
    from phrase_fixtures import stream


class TestPhraseDefinitions(TestCase):
    def test_catalogue(self):
        validate_phrases()
        validate_patterns()
        self.assertGreaterEqual(len(PHRASES), 130)
        self.assertEqual(len(set(r.category for r in PHRASES)), 12)

    def test_every_literal(self):
        for rule in PHRASES:
            for variant in rule.variants:
                with self.subTest(rule=rule.key, variant=variant):
                    hits = match_phrases(stream(variant))
                    self.assertEqual([(h.key, h.variant) for h in hits], [(rule.key, variant)])

    def test_duplicate_identifiers(self):
        with self.assertRaises(ValueError):
            validate_phrases((PHRASES[0], PHRASES[0]))
        with self.assertRaises(ValueError):
            validate_patterns((PATTERNS[0], PATTERNS[0]))

    def test_canonical_collision(self):
        with self.assertRaises(ValueError):
            validate_phrases((PhraseRule("a", "test", "A", ("it's true",)),
                              PhraseRule("b", "test", "B", ("IT’S TRUE",))))

    def test_invalid_phrase(self):
        for variants in ((), ("",), ("single",), ("for, example",), ("a  b",)):
            with self.subTest(variants=variants), self.assertRaises(ValueError):
                validate_phrases((replace(PHRASES[0], variants=variants),))

    def test_invalid_headers(self):
        for rule in (replace(PHRASES[0], key="bad key"), replace(PHRASES[0], category=""),
                     replace(PHRASES[0], label=" ")):
            with self.assertRaises(ValueError):
                validate_phrases((rule,))

    def test_duplicate_pattern_anchors(self):
        rule = PatternRule("alpha", "demo", "Alpha", ("either",), ("or",))
        with self.assertRaises(ValueError):
            validate_patterns((rule, replace(rule, key="beta", pivots=("OR",))))

    def test_invalid_pattern_options(self):
        for options in ({"gap": 0}, {"tail": 21}, {"tail": True}, {"separators": ("?",)},
                        {"pivots": ()}, {"openings": ()}, {"adjacent": False},
                        {"mode": "clause"}, {"mode": "unknown"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate_patterns((replace(PATTERNS[0], **options),))

    def test_custom_phrase(self):
        rule = PhraseRule("research", "academic", "Our results", ("our results",))
        words = stream("Our results improved")
        self.assertEqual(match_phrases(words, (rule,))[0].key, "research")
        self.assertEqual(match_phrases(words), ())
