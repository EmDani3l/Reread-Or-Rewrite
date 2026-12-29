"""Context-sensitive personal references, linking words and style markers."""

from dataclasses import replace
from unittest import TestCase

from analysis.descriptive import calculate_passage_statistics
from analysis.passage import LinguisticToken, ProcessedPassage, TextSpan, WrittenWord
from analysis.structure import align_words
from analysis.words import extract_word_spans


def groups(*items: tuple[str, str, str], question: bool = False):
    text = " ".join(w for w, _, _ in items) + ("?" if question else ".")
    words = tuple(WrittenWord(s, s.extract(text).casefold(), ()) for s in extract_word_spans(text))
    start = 0
    tokens = []
    for word, pos, tag in items:
        end = start + len(word)
        tokens.append(LinguisticToken(TextSpan(start, end), word.casefold(), pos, tag))
        start = end + 1
    sentence = TextSpan(0, len(text))
    p = ProcessedPassage(text, words, tokens=tuple(tokens), sentences=(sentence,),
                         paragraphs=(sentence,))
    return calculate_passage_statistics(replace(p, alignments=align_words(p)), check=True).grammar.groups


class TestWordGroups(TestCase):
    def test_person_categories(self):
        g = groups(*((word, "PRON", "PRP") for word in ("I", "we", "you", "it", "them")))
        self.assertEqual(dict(g.personal_pronouns.counts), {
            "first_singular": 1, "first_plural": 1, "second": 1, "third_singular": 1,
            "third_number_unspecified": 1,
        })
        self.assertEqual(g.personal_share("first_plural"), 20)

    def test_possessive_determiners(self):
        g = groups(("Our", "DET", "PRP$"), ("my", "PRON", "PRP$"), ("you", "PRON", "PRP"))
        self.assertEqual(g.personal_references.total, 3)
        self.assertEqual(g.personal_pronouns.total, 1)
        self.assertEqual(g.personal_share("second"), 100)
        self.assertEqual(g.pronoun_types.count("possessive_determiner"), 2)

    def test_her_as_object_or_determiner(self):
        g = groups(("her", "PRON", "PRP"), ("her", "PRON", "PRP$"))
        self.assertEqual(g.personal_references.count("third_singular"), 2)
        self.assertEqual(g.personal_pronouns.count("third_singular"), 1)
        self.assertEqual(g.pronoun_types.spans("possessive_determiner"), (TextSpan(4, 7),))

    def test_reflexive(self):
        g = groups(("myself", "PRON", "PRP"), ("ourselves", "PRON", "PRP"))
        self.assertEqual(g.pronoun_types.count("reflexive"), 2)
        self.assertEqual(g.personal_references.count("first_plural"), 1)

    def test_they_has_no_assumed_number(self):
        g = groups(("They", "PRON", "PRP"), ("their", "DET", "PRP$"))
        self.assertEqual(g.personal_references.counts, (("third_number_unspecified", 2),))

    def test_demonstrative(self):
        g = groups(("This", "PRON", "DT"), ("that", "DET", "DT"), ("that", "SCONJ", "IN"))
        self.assertEqual(g.pronoun_types.counts, (("demonstrative", 1),))
        self.assertIsNone(g.personal_share("second"))

    def test_interrogative(self):
        g = groups(("Who", "PRON", "WP"), ("left", "VERB", "VBD"), question=True)
        self.assertEqual(g.pronoun_types.count("interrogative"), 1)

    def test_ambiguous_wh(self):
        g = groups(("people", "NOUN", "NNS"), ("who", "PRON", "WP"))
        self.assertEqual(g.pronoun_types.counts, (("wh_ambiguous", 1),))

    def test_indefinite_pronoun(self):
        g = groups(("Someone", "PRON", "NN"), ("anyone", "PRON", "NN"))
        self.assertEqual(g.pronoun_types.count("indefinite"), 2)

    def test_conjunction_forms(self):
        g = groups(("And", "CCONJ", "CC"), ("because", "SCONJ", "IN"), ("and", "CCONJ", "CC"))
        self.assertEqual(g.conjunctions.counts, (("and", 2), ("because", 1)))
        self.assertEqual(g.linking.total, 0)

    def test_context_dependent(self):
        g = groups(("Since", "SCONJ", "IN"), ("while", "SCONJ", "IN"), ("as", "ADP", "IN"))
        self.assertEqual(g.linking.counts, (("context_dependent", 3),))
        self.assertEqual(g.conjunctions.total, 2)

    def test_all_linking_groups(self):
        words = ("Moreover", "However", "Thus", "Finally", "Indeed", "Likewise", "Overall")
        g = groups(*((w, "ADV", "RB") for w in words))
        self.assertEqual(dict(g.linking.counts), dict.fromkeys(
            ("addition", "contrast", "consequence", "sequence", "emphasis", "comparison", "conclusion"), 1
        ))
        self.assertEqual(g.linking_forms.count("moreover"), 1)

    def test_contextual_link(self):
        g = groups(("overall", "ADJ", "JJ"), ("overall", "ADV", "RB"))
        self.assertEqual(g.linking.count("conclusion"), 1)

    def test_modal_can_and_may(self):
        g = groups(("can", "NOUN", "NN"), ("can", "AUX", "MD"), ("May", "PROPN", "NNP"),
                   ("may", "AUX", "MD"), ("will", "NOUN", "NN"))
        self.assertEqual(dict(g.modals.counts), {"can": 1, "may": 1})

    def test_contracted_modals(self):
        g = groups(("ca", "AUX", "MD"), ("wo", "AUX", "MD"), ("’ll", "AUX", "MD"),
                   ("'d", "AUX", "VBD"))
        self.assertEqual(g.modals.counts, (("will", 2), ("can", 1)))

    def test_multiple_groups(self):
        g = groups(("particularly", "ADV", "RB"))
        self.assertEqual(g.linking.count("emphasis"), 1)
        self.assertEqual(g.style.count("intensifier"), 1)

    def test_style_markers(self):
        g = groups(("Perhaps", "ADV", "RB"), ("likely", "ADJ", "JJ"), ("clearly", "ADV", "RB"),
                   ("slightly", "ADV", "RB"), ("highly", "ADV", "RB"))
        self.assertEqual(dict(g.style.counts),
                         {"possibility": 1, "probability": 1, "certainty": 1,
                          "mitigator": 1, "intensifier": 1})

    def test_negation(self):
        g = groups(("no", "DET", "DT"), ("not", "PART", "RB"), ("never", "ADV", "RB"),
                   ("n’t", "PART", "RB"), ("No", "PROPN", "NNP"))
        self.assertEqual(g.style.counts, (("negation", 4),))

    def test_no_noun_match(self):
        g = groups(("Will", "PROPN", "NNP"), ("US", "PROPN", "NNP"), ("very", "ADJ", "JJ"))
        self.assertEqual((g.personal_references.total, g.modals.total, g.style.total), (0, 0, 0))
