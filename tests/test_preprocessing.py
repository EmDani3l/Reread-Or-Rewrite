"""Phase 3.3 integration tests. These require the installed English pipeline."""

from unittest import TestCase
from unittest.mock import Mock, patch

from analysis.numerical_preprocessing import preprocess_numbers
from analysis.passage import ProcessedPassage, TextSpan, WrittenWord
from analysis.preprocessing import extract_tokens, get_nlp, parse_text, preprocess_structure
from analysis.words import extract_word_spans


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

class TestStructuralPipeline(TestCase):
    def prepare(self, text: str) -> ProcessedPassage:
        words = tuple(
            WrittenWord(s, s.extract(text).casefold(), ())
            for s in extract_word_spans(text)
        )
        return ProcessedPassage(text, words)

    def test_empty(self):
        for text in ("", " \n\t"):
            result = preprocess_structure(self.prepare(text))
            self.assertEqual((result.tokens, result.sentences, result.alignments), ((), (), ()))

    def test_model_boundaries(self):
        result = preprocess_structure(self.prepare("Cats sleep. Dogs run."))
        self.assertEqual([s.extract(result.original_text) for s in result.sentences],
                         ["Cats sleep.", "Dogs run."])

    def test_token_indices_use_filtered_tokens(self):
        result = preprocess_structure(self.prepare("I   don't know."))
        indices = result.alignments[1].token_indices
        self.assertEqual([result.tokens[i].span.extract(result.original_text) for i in indices],
                         ["do", "n't"])

    def test_paragraphs(self):
        result = preprocess_structure(self.prepare("Heading\r\n\r\nWe wrote a report."))
        self.assertEqual(len(result.paragraphs), 2)
        for sentence in result.sentences:
            self.assertTrue(any(p.start <= sentence.start and sentence.end <= p.end
                                for p in result.paragraphs))

    def test_lists(self):
        text = "Tasks:\n1. Review 43 reports\n2) Edit drafts\n• Save files"
        result = preprocess_structure(self.prepare(text))
        self.assertEqual(len(result.list_markers), 3)
        self.assertEqual([n.span.extract(text) for n in result.numbers], ["43"])
        self.assertNotIn("1", result.wording_terms)
        starts = {s.start for s in result.sentences}
        self.assertTrue(all(m.span.start in starts for m in result.list_markers))

    def test_preserve_numerical_analysis(self):
        source = preprocess_numbers(self.prepare("Costs rose from $2 to 5 million."))
        result = preprocess_structure(source)
        self.assertIs(result.numerical_analysis, source.numerical_analysis)
        self.assertEqual(result.words, source.words)
        self.assertEqual(len(result.alignments), source.word_count)

    def test_protected_positions(self):
        text = "Dr. Lee paid $2.50 at 3 p.m. Visit https://example.com."
        result = preprocess_structure(self.prepare(text))
        for part in ("Dr.", "$2.50", "3 p.m.", "https://example.com"):
            a = text.index(part)
            self.assertFalse(any(a < s.start < a + len(part) for s in result.sentences))

    def test_immutable_and_repeatable(self):
        source = self.prepare("We write.\n\nWe revise.")
        result = preprocess_structure(source)
        self.assertEqual(source.alignments, ())
        self.assertEqual(result, preprocess_structure(result))

    def test_one_pipeline_call(self):
        model = get_nlp()
        with patch("analysis.preprocessing.get_nlp", return_value=Mock(wraps=model)) as get:
            wrapped = get.return_value
            wrapped.meta = model.meta
            preprocess_structure(self.prepare("First paragraph.\n\nSecond paragraph."))
            wrapped.make_doc.assert_called_once()
            wrapped.assert_called_once()

    def test_versions(self):
        result = preprocess_structure(self.prepare("Hello."))
        self.assertTrue(result.spacy_version)
        self.assertTrue(result.model_version.startswith("en_core_web_sm "))
