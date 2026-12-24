"""Phase 3.3 integration tests. These require the installed English pipeline."""

from unittest import TestCase

from analysis.passage import TextSpan
from analysis.preprocessing import extract_tokens, get_nlp, parse_text


class TestPreprocessing(TestCase):
    def test_reuse_pipeline_but_process_each_passage(self):
        first_pipeline = get_nlp()
        first = parse_text("Cats run.")
        second = parse_text("Dogs sleep.")

        self.assertIs(get_nlp(), first_pipeline)
        self.assertNotIn("ner", first_pipeline.pipe_names)
        self.assertEqual(first.text, "Cats run.")
        self.assertEqual(second.text, "Dogs sleep.")

    def test_repeated_words_keep_their_positions_across_whitespace(self):
        text = "Cats  chase cats.\nCats sleep."
        doc = parse_text(text)
        tokens = extract_tokens(doc)

        self.assertEqual(doc.text, text)
        self.assertEqual(
            [token.span.extract(text) for token in tokens],
            ["Cats", "chase", "cats", ".", "Cats", "sleep", "."],
        )
        self.assertEqual(tokens[0].span, TextSpan(0, 4))
        self.assertEqual(tokens[2].span, TextSpan(12, 16))
        self.assertEqual(tokens[4].span, TextSpan(18, 22))

    def test_contraction_and_grammar_annotations(self):
        text = "I don't know."
        doc = parse_text(text)
        tokens = extract_tokens(doc)
        self.assertEqual(
            [token.span.extract(text) for token in tokens],
            ["I", "do", "n't", "know", "."],
        )
        self.assertTrue(doc.has_annotation("SENT_START"))
        # Check the fields against the model, without hardcoding its predictions.
        for source, result in zip(doc, tokens, strict=True):
            self.assertTrue(result.lemma and result.pos and result.tag)
            self.assertEqual(result.lemma, source.lemma_)
            self.assertEqual(result.pos, source.pos_)
            self.assertEqual(result.tag, source.tag_)