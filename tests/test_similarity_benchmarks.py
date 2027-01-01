"""Test the benchmark with controlled clocks and prepared fixtures, independent of machine speed."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.run import ProcessedRun
from analysis.similarity import calculate_similarity
from analysis.similarity_timing import STAGES, collect_timings, stage
from analysis.validation import DEFAULT_LIMITS, validate_run
from benchmarks import similarity as bench
from benchmarks.statistics import scenarios as previous

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


class TestSimilarityBenchmarks(TestCase):
    @classmethod
    def setUpClass(cls):
        a = prepared("Green tea.")
        cls.submission = ProcessedRun((a, a), (), (), None)
        cls.inputs = ["Green tea."] * 2
        cls.stats = calculate_run_statistics(cls.submission)

    def test_workloads(self):
        cases = bench.scenarios()
        self.assertEqual(len(cases), 30)
        self.assertEqual(dict(list(cases.items())[:20]), previous())
        for name, texts in cases.items():
            with self.subTest(name=name):
                self.assertTrue(validate_run(texts).is_valid)
                self.assertEqual(bench.settings(name).max_n,
                                 10 if name in ("maximum-ngram", "six-maximum-ngram") else 5)

    def test_six_cases(self):
        cases = bench.scenarios()
        for key in ("six-shared", "six-disjoint", "six-maximum-ngram"):
            self.assertEqual(len(set(cases[key])), 6)
        self.assertGreater(sum(map(len, cases["six-maximum-ngram"])), DEFAULT_LIMITS.max_total_characters * 0.9)
        a, b = cases["six-disjoint"][:2]
        self.assertFalse(set(a.split()) & set(b.split()))

    def test_synthetic_relationships(self):
        cases = bench.scenarios()
        self.assertEqual(len(set(cases["identical"])), 1)
        a, b = cases["proportional"]
        self.assertEqual(b, a + " " + a)
        x, y = cases["partial-overlap"]
        self.assertEqual(len(set(x.split()) & set(y.split())), 360)

    def test_standard_medians(self):
        # Each sample has five timestamps. Total excludes the final diagnostic interval.
        ticks = [0, 1, 10, 11, 16, 16, 24, 25, 29, 36, 36, 41, 48, 50, 56]
        with patch.object(bench, "prepare_run", return_value=self.submission) as prep, \
                patch.object(bench, "perf_counter", side_effect=ticks):
            t = bench.measure(self.inputs, 3)
        self.assertEqual(prep.call_count, 3)
        self.assertEqual((t.words, t.pairs), (4, 1))
        self.assertEqual(t.values, {"Prepare": 5000, "Stats": 7000, "Similarity": 2000,
                                    "Check": 6000, "Total": 13000})

    def test_no_queries_in_standard_mode(self):
        with patch.object(bench, "prepare_run", return_value=self.submission), \
                patch.object(bench, "_queries", side_effect=AssertionError("expanded rows")):
            self.assertEqual(tuple(bench.measure(self.inputs, 1).values), bench.TIMES)

    def test_detailed_one_pass(self):
        with patch.object(bench, "prepare_run", return_value=self.submission), \
                patch.object(bench, "calculate_similarity", wraps=calculate_similarity) as score, \
                patch.object(bench, "perf_counter", side_effect=range(13)):
            values = bench.measure(self.inputs, 1, detailed=True, discovery=DiscoveryConfig(3, 3)).values
        self.assertEqual(score.call_count, 1)
        self.assertEqual(tuple(values), bench.TIMES + STAGES + bench.QUERIES)
        self.assertEqual(values["Total"], 3000)
        for key in bench.QUERIES:
            self.assertEqual(values[key], 1000)

    def test_cache_misses_and_exclusive_timings(self):
        # One vocabulary index build, one scoring pair, four shared phrase vectors.
        with patch("analysis.similarity_timing.perf_counter", side_effect=range(14)) as clock:
            with collect_timings() as elapsed:
                calculate_similarity(self.stats, check=True)
        self.assertEqual(clock.call_count, 14)
        self.assertEqual(elapsed, {"VocabIndex": 1, "VocabScore": 1, "PhraseVec": 4, "PhraseScore": 5})

    def test_no_clock_reads_by_default(self):
        with patch("analysis.similarity_timing.perf_counter", side_effect=AssertionError("clock")):
            calculate_similarity(self.stats, check=True)

    def test_nested_context_cleanup(self):
        with patch("analysis.similarity_timing.perf_counter", side_effect=range(4)):
            with collect_timings() as outer:
                with self.assertRaises(RuntimeError), collect_timings(), stage("VocabScore"):
                    raise RuntimeError
                with stage("VocabIndex"):
                    pass
        self.assertEqual(outer["VocabScore"], 0)
        self.assertEqual(outer["VocabIndex"], 1)

    def test_traces_are_separate(self):
        trace_values = [(10, 90), (1, 2), (1, 3), (1, 4),
                        (50, 60), (1, 8), (1, 7), (1, 6),
                        (20, 40), (1, 5), (1, 8), (1, 1)]
        with patch.object(bench, "prepare_run", return_value=self.submission) as prep, \
                patch.object(bench, "tracemalloc") as tracer, patch.object(bench, "gc"):
            tracer.is_tracing.return_value = False
            tracer.get_traced_memory.side_effect = trace_values
            m = bench.measure_memory(self.inputs, 3)
        self.assertEqual(prep.call_count, 1)
        self.assertEqual((tracer.start.call_count, tracer.stop.call_count), (12, 12))
        self.assertEqual(m.values, {"Retained": 20, "Peak": 60, "PeakExtra": 20,
                                    "Matrix": 5, "WordPage": 7, "PhrasePage": 4})

    def test_trace_excludes_statistics_and_checks(self):
        calls = []
        with patch.object(bench, "prepare_run", return_value=self.submission), \
                patch.object(bench, "tracemalloc") as tracer, patch.object(bench, "gc"), \
                patch.object(bench, "calculate_run_statistics",
                             side_effect=lambda *a, **k: calls.append("stats") or self.stats), \
                patch.object(bench, "check_similarity", side_effect=lambda *a: calls.append("check")):
            tracer.is_tracing.return_value = False
            tracer.start.side_effect = lambda *a: calls.append("start")
            tracer.stop.side_effect = lambda: calls.append("stop")
            tracer.get_traced_memory.return_value = (2, 4)
            bench.measure_memory(self.inputs)
        self.assertEqual(calls, ["stats", "start", "stop", "check"] + ["start", "stop"] * 3)

    def test_tracer_cleanup_on_failure(self):
        with patch.object(bench, "prepare_run", return_value=self.submission), \
                patch.object(bench, "tracemalloc") as tracer, patch.object(bench, "gc"), \
                patch.object(bench, "calculate_similarity", side_effect=ValueError):
            tracer.is_tracing.return_value = False
            with self.assertRaises(ValueError):
                bench.measure_memory(self.inputs)
            tracer.stop.assert_called_once()

    def test_respect_existing_tracer(self):
        with patch.object(bench, "tracemalloc") as tracer:
            tracer.is_tracing.return_value = True
            with self.assertRaises(RuntimeError):
                bench.measure_memory(self.inputs)
            tracer.stop.assert_not_called()

    def test_bad_repeat(self):
        for repeat in (True, 0, -1):
            with self.assertRaises(ValueError):
                bench.measure(self.inputs, repeat)
            with self.assertRaises(ValueError):
                bench.measure_memory(self.inputs, repeat)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            bench.measure(["", "red"], 1)

    def test_invalid_cli(self):
        with redirect_stderr(StringIO()), patch.object(bench, "_load_model") as load:
            for options in (["--repeat", "0"], ["--case", "unknown"], ["--memory", "--detailed"]):
                with self.assertRaises(SystemExit):
                    bench.main(options)
            load.assert_not_called()

    def test_cli_modes_and_defaults(self):
        for mode, column, repeats in (([], "Total", 5), (["--detailed"], "PhraseVec", 5),
                                      (["--memory"], "PeakExtra", 1)):
            out = StringIO()
            with patch.object(bench, "_load_model") as load, redirect_stdout(out), \
                    patch.object(bench, "prepare_run", return_value=self.submission) as prep, \
                    patch.object(bench, "gc"), patch.object(bench, "tracemalloc") as trace:
                trace.is_tracing.return_value = False
                trace.get_traced_memory.return_value = (20, 25)
                bench.main(["--case", "short", *mode])
            self.assertEqual(prep.call_count, repeats + 1)
            load.assert_called_once()
            self.assertIn(column, out.getvalue())
            self.assertIn("short", out.getvalue())
            self.assertNotIn("combined-limit", out.getvalue())
            self.assertIn("Similarity", out.getvalue())
