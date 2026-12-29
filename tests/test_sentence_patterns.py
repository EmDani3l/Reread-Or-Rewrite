"""Anchor constraints, bounded slots, competition and original-text evidence."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

from analysis.descriptive import calculate_passage_statistics
from analysis.passage import TextSpan
from analysis.punctuation import classify_punctuation

from analysis.pattern_definitions import PATTERNS, PatternRule
from analysis.sentence_patterns import match_patterns

if __package__:
    from .phrase_fixtures import prepared, stream, summary
else:
    from phrase_fixtures import prepared, stream, summary


class TestSentencePatterns(TestCase):
    def test_each_template(self):
        examples = {
            "not_about_but_about": "It's not about luck, it's about effort.",
            "not_its": "It's not luck, it's effort.",
            "not_only_but_also": "Not only speed but also reliability.",
            "not_just_but": "Not just speed but accuracy.",
            "not_but": "The problem is not cost but quality.",
            "rather_than_clause": "Rather than guessing, we asked.",
            "instead_of_clause": "Instead of driving, we walked.",
            "both_and": "Both speed and accuracy improved.",
            "either_or": "Choose either tea or coffee.",
            "neither_nor": "Neither route nor method was suitable.",
            "whether_or": "Whether successful or unsuccessful, we learn.",
            "from_to": "From planning to implementation, it took months.",
            "more_more": "The more we practise, the more we improve.",
            "more_less": "The more we automate, the less we spend.",
            "if_then": "If costs rise, then sales fall.",
            "although_clause": "Although it works, it costs more.",
            "while_clause": "While we waited, they worked.",
            "even_if_clause": "Even if it fails, we learn.",
            "key_to_is": "The key to success is consistency.",
            "one_of_is": "One of the main challenges is time.",
            "comparative_adj": "A more effective approach.",
            "superlative_adj": "The least effective approach.",
        }
        self.assertEqual(set(examples), {r.key for r in PATTERNS})
        for key, text in examples.items():
            with self.subTest(key=key):
                s = summary(text, adjectives=("effective",)).patterns
                self.assertEqual(s.counts.counts, ((key, 1),))

    def test_every_anchor_variant(self):
        for r in PATTERNS:
            for start in r.openings:
                for pivot in r.pivots or ("",):
                    gap = r.separators[0] + " "
                    text = start + " red"
                    if r.mode != "degree":
                        text += gap + (pivot + " " if pivot else "") + "blue"
                    with self.subTest(key=r.key, text=text):
                        self.assertEqual(summary(text, adjectives=("red",)).patterns.counts.count(r.key), 1)

    def test_source_evidence(self):
        text = "It’s not about the quantity of data, it is about the quality of analysis."
        m, = summary(text).patterns.matches
        self.assertEqual([a.extract(text) for a in m.anchors], ["It’s not about", "it is about"])
        self.assertEqual([a.extract(text) for a in m.sections],
                         ["the quantity of data", "the quality of analysis"])
        self.assertEqual(m.variant, "it's not about … it is about")
        self.assertEqual(m.span.extract(text), text[:-1])
        self.assertEqual(m.sentence_indices, (0,))
        self.assertEqual(m.paragraph_index, 0)

    def test_adjacent_sentences(self):
        s = summary("It's not about winning.", "It's about improving.").patterns
        self.assertEqual(s.matches[0].sentence_indices, (0, 1))
        self.assertEqual(s.sentence_coverage, 100)
        self.assertEqual(s.total, 1)

    def test_reframing_separators(self):
        for sep in (",", ";", ":", "—", "–", "--", "."):
            with self.subTest(sep=sep):
                self.assertEqual(summary(f"It isn't speed{sep} it's accuracy.").patterns.total, 1)

    def test_same_paragraph_required(self):
        self.assertEqual(summary("It's not speed.\n\n", "It's quality.").patterns.total, 0)

    def test_no_intervening_sentence(self):
        self.assertEqual(summary("It's not speed.", "Wait.", "It's quality.").patterns.total, 0)

    def test_no_list_crossing(self):
        self.assertEqual(summary("- It's not luck.\n", "- It's work.").patterns.total, 0)

    def test_no_implicit_sentence_crossing(self):
        self.assertEqual(summary("Both experiments worked.", "We read and wrote.").patterns.total, 0)
        self.assertEqual(summary("If we wait", "then they leave").patterns.total, 0)
        self.assertEqual(summary("It's not speed", "it's quality").patterns.total, 0)

    def test_missing_parts(self):
        for text in ("Both and accuracy", "Either tea or", "If X, then", "Although, we left",
                     "It's not about X, it's about.", "It's not about, it's about Y.",
                     "Not only speed but accuracy.", "Not just speed but also.", "Whether or not."):
            with self.subTest(text=text):
                self.assertEqual(summary(text).patterns.total, 0)

    def test_opening_constraint(self):
        self.assertEqual(summary("We left rather than waiting, they stayed.").patterns.total, 0)
        self.assertEqual(summary("Although it works, we left.").patterns.total, 1)

    def test_anchored_words_must_be_contiguous(self):
        self.assertEqual(summary("Not only speed but, also quality.").patterns.total, 0)
        self.assertEqual(summary("Rather, than guessing, we asked.").patterns.total, 0)

    def test_reference_boundary(self):
        self.assertEqual(summary("Both me@example.org and cats").patterns.total, 0)
        self.assertEqual(summary("Both cats and https://example.org").patterns.total, 0)

    def test_numerical_slot(self):
        text = "It's not about spending $500, it's about spending $500 wisely."
        hit, = summary(text, numbers=("$500", "$500")).patterns.matches
        self.assertEqual([s.extract(text) for s in hit.sections],
                         ["spending $500", "spending $500 wisely"])

    def test_punctuation_inside_numerical_slots(self):
        for left, right, kind in (("10:30", "15:30", "time"), ("10–20", "15–30", "range")):
            text = f"It's not {left}, it's {right}."
            p = prepared(text)
            spans = [TextSpan(text.index(v), text.index(v) + len(v)) for v in (left, right)]
            specials = tuple(Mock(span=a, kind=kind, excluded_spans=(a,)) for a in spans)
            p = classify_punctuation(replace(p, special_numbers=specials))
            result = calculate_passage_statistics(p, check=True)
            m, = result.phrases.patterns.matches
            self.assertEqual([a.extract(text) for a in m.sections], [left, right])

    def test_two_slots_with_numerical_endpoints(self):
        text = "From 20 to 30, prices rose."
        hit, = summary(text, numbers=("20", "30")).patterns.matches
        self.assertEqual([s.extract(text) for s in hit.sections], ["20", "30"])

    def test_gap_length(self):
        for count in (1, 12, 13):
            text = "Both " + "word " * count + "and cats"
            self.assertEqual(summary(text).patterns.total, int(count <= 12))

    def test_tail_length_and_clause_boundary(self):
        for n in (1, 20, 21):
            text = "Both cats and " + "word " * n + ", stop."
            self.assertEqual(summary(text).patterns.total, int(n <= 20))

    def test_overall_limit(self):
        a = "alpha bravo charlie delta echo"
        b = "one two three four five"
        for pivot in (b, b + " six"):
            rule = PatternRule("test", "test", "Test", (a,), (pivot,))
            text = a + " " + "x " * 20 + pivot + " " + "y " * 20
            hits = match_patterns(stream(text), (rule,))
            self.assertEqual(len(hits), int(pivot == b))

    def test_degree_requires_adjective(self):
        self.assertEqual(summary("More data is needed.").patterns.total, 0)
        s = summary("Less expensive and most effective.", adjectives=("expensive", "effective"))
        self.assertEqual(s.patterns.total, 2)

    def test_nearest_pivot(self):
        text = "Either tea or coffee or juice, please."
        hit, = summary(text).patterns.matches
        self.assertEqual([s.extract(text) for s in hit.sections], ["tea", "coffee or juice"])

    def test_overlap_resolution(self):
        r = next(r for r in PATTERNS if r.key == "both_and")
        specific = replace(r, key="specific", openings=("both red",), priority=2)
        words = stream("Both red cars and blue cars.")
        self.assertEqual([m.key for m in match_patterns(words, (r, specific))], ["specific"])

    def test_independent_nested_matches(self):
        s = summary("Although both speed and quality improved, costs rose.").patterns
        self.assertEqual([m.key for m in s.matches], ["although_clause", "both_and"])
        self.assertEqual(s.sentence_coverage, 100)

    def test_multiple_same_sentence(self):
        s = summary("Both red and blue, both black and white.").patterns
        self.assertEqual(s.counts.count("both_and"), 2)
        self.assertEqual(s.sentence_coverage, 100)
