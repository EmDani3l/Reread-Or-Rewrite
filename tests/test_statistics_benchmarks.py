"""Check the benchmark's arithmetic and workload, without speed thresholds."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from analysis.passage import ProcessedPassage, TextSpan, WordAlignment, WrittenWord
from analysis.run import ProcessedRun
from analysis.validation import DEFAULT_LIMITS, validate_run
from analysis.version import PreprocessingVersions
from benchmarks import statistics as bench


def sample_run() -> ProcessedRun:
    span = TextSpan(0, 3)
    p = ProcessedPassage("cat", (WrittenWord(span, "cat", ("cat",)),),
                         sentences=(span,), paragraphs=(span,),
                         alignments=(WordAlignment(0, (), 0, 0),))
    return ProcessedRun((p, p), (), (), PreprocessingVersions("a", "b", "c", "d"))


class TestStatisticsBenchmarks(TestCase):
    def test_all_cases_are_valid(self):
        cases = bench.scenarios()
        self.assertEqual(len(cases), 20)
        for key, texts in cases.items():
            with self.subTest(case=key):
                self.assertTrue(validate_run(texts).is_valid)

    def test_limit_and_duplicate_cases(self):
        cases = bench.scenarios()
        self.assertEqual(sum(map(len, cases["combined-limit"])), DEFAULT_LIMITS.max_total_characters)
        self.assertEqual(len(set(cases["duplicates"])), 1)
        self.assertEqual(len(cases["duplicates"]), 6)

    def test_vocabulary_cases_have_equal_length(self):
        cases = bench.scenarios()
        a, b = cases["vocabulary"][0], cases["repetition"][0]
        self.assertEqual(len(a), len(b))
        self.assertGreater(len(set(a.split())), len(set(b.split())))

    def test_measurements_and_median(self):
        # Prep 1, 8, 5 seconds. Stats 9, 1, 7. Total 10, 9, 12. Checks 1, 2, 3.
        ticks = [0, 1, 10, 11, 11, 19, 20, 22, 22, 27, 34, 37]
        with patch.object(bench, "perf_counter", side_effect=ticks), \
                patch.object(bench, "prepare_run", return_value=sample_run()) as prepare:
            t = bench.measure(["cat", "cat"], 3)
        self.assertEqual(prepare.call_count, 3)
        self.assertEqual((t.characters, t.words, t.unique, t.passages), (6, 2, 1, 2))
        self.assertEqual((t.preprocessing_ms, t.statistics_ms, t.checking_ms, t.total_ms),
                         (5000, 7000, 2000, 10000))

    def test_invalid_repeat(self):
        for value in (0, -1, True):
            with self.assertRaises(ValueError):
                bench.measure(["cat", "cat"], value)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            bench.measure(["", "cat"], 1)

    def test_bad_options_before_loading(self):
        with patch.object(bench, "_load_model") as load, redirect_stderr(StringIO()):
            for args in (["--case", "missing"], ["--repeat", "0"]):
                with self.assertRaises(SystemExit):
                    bench.main(args)
            load.assert_not_called()

    def test_single_case_and_warmup(self):
        output = StringIO()
        with patch.object(bench, "_load_model") as load, redirect_stdout(output), \
                patch.object(bench, "prepare_run", return_value=sample_run()) as prepare:
            bench.main(["--case", "short", "--repeat", "2"])
        load.assert_called_once()
        self.assertEqual(prepare.call_count, 3)
        self.assertIn("short", output.getvalue())
        self.assertNotIn("combined-limit", output.getvalue())
        self.assertIn("MATTR", output.getvalue())
