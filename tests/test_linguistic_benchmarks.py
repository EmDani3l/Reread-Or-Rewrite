"""Benchmark configuration, scope, duplicate reuse, medians and cleanup."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from analysis.descriptive import calculate_run_statistics
from analysis.ngrams import DiscoveryConfig
from analysis.run import ProcessedRun
from analysis.statistics_timing import STAGES, collect_timings, stage
from benchmarks import statistics as bench
from benchmarks.linguistic import scenarios, settings

if __package__:
    from .phrase_fixtures import prepared
else:
    from phrase_fixtures import prepared


class TestLinguisticBenchmarks(TestCase):
    @classmethod
    def setUpClass(cls):
        p = prepared("Green tea. Green tea.")
        cls.submission = ProcessedRun((p, p), (), (), None)

    def test_workloads(self):
        self.assertEqual(set(scenarios()), {"grammar", "phrases", "patterns", "shared", "disjoint",
                                            "extended", "overlap", "dense-repetition",
                                            "maximum-ngram", "mixed"})
        self.assertEqual(len(set(scenarios()["shared"])), 6)
        self.assertIn("echo " * 100, scenarios()["dense-repetition"][0])

    def test_only_maximum_case_changes_settings(self):
        for name in bench.scenarios():
            self.assertEqual(settings(name), DiscoveryConfig(2, 10 if name == "maximum-ngram" else 5))

    def test_stages_exclude_checks_and_duplicate_reuse(self):
        with patch("analysis.statistics_timing.perf_counter", side_effect=range(10)) as clock:
            with collect_timings() as elapsed:
                s = calculate_run_statistics(self.submission, check=True)
        self.assertIs(s.passages[0], s.passages[1])
        self.assertEqual(clock.call_count, 10)
        self.assertEqual(elapsed, dict.fromkeys(STAGES, 1.0))

    def test_off_by_default(self):
        with patch("analysis.statistics_timing.perf_counter", side_effect=AssertionError("clock")):
            calculate_run_statistics(self.submission)

    def test_restoration(self):
        with patch("analysis.statistics_timing.perf_counter", side_effect=range(4)):
            with collect_timings() as outer:
                with self.assertRaises(ValueError), collect_timings(), stage("Grammar"):
                    raise ValueError
                with stage("Basic"):
                    pass
            with stage("Discovery"):
                pass
        self.assertEqual(outer["Grammar"], 0)
        self.assertEqual(outer["Basic"], 1)

    def test_detailed_uses_one_pass(self):
        with patch.object(bench, "prepare_run", return_value=self.submission), \
                patch.object(bench, "calculate_run_statistics", wraps=calculate_run_statistics) as calc, \
                patch("analysis.statistics_timing.perf_counter", side_effect=range(20)):
            result = bench.measure(["A", "A"], 2, detailed=True, discovery=DiscoveryConfig(2, 10))
        self.assertEqual(result.metadata.discovery.max_n, 10)
        self.assertEqual(calc.call_count, 2)
        self.assertEqual(result.stages_ms, (1000,) * 5)

    def test_memory_medians_and_scope(self):
        with patch.object(bench, "prepare_run", return_value=self.submission) as prep, \
                patch.object(bench, "tracemalloc") as trace, patch.object(bench, "gc"):
            trace.is_tracing.return_value = False
            trace.get_traced_memory.side_effect = [(10, 90), (50, 60), (20, 40)]
            m = bench.measure_memory(["A", "A"], 3)
        self.assertEqual(prep.call_count, 1)
        self.assertEqual((trace.start.call_count, trace.stop.call_count), (3, 3))
        self.assertEqual((m.retained_bytes, m.peak_bytes, m.headroom_bytes), (20, 60, 20))

    def test_memory_existing_tracer(self):
        with patch.object(bench, "tracemalloc") as trace:
            trace.is_tracing.return_value = True
            with self.assertRaises(RuntimeError):
                bench.measure_memory(["A", "A"])
            trace.stop.assert_not_called()

    def test_memory_cleanup(self):
        with patch.object(bench, "prepare_run", return_value=self.submission), \
                patch.object(bench, "calculate_run_statistics", side_effect=ValueError), \
                patch.object(bench, "tracemalloc") as trace, patch.object(bench, "gc"):
            trace.is_tracing.return_value = False
            with self.assertRaises(ValueError):
                bench.measure_memory(["A", "A"])
            trace.stop.assert_called_once()

    def test_invalid_repeat(self):
        for value in (-1, 0, True):
            with self.assertRaises(ValueError):
                bench.measure_memory(["A", "A"], value)

    def test_separate_modes(self):
        with patch.object(bench, "_load_model") as load, redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                bench.main(["--memory", "--detailed"])
            load.assert_not_called()

    def test_memory_command(self):
        out = StringIO()
        with patch.object(bench, "_load_model"), redirect_stdout(out), \
                patch.object(bench, "prepare_run", return_value=self.submission), \
                patch.object(bench, "measure_memory", return_value=bench.Memory(2, 2, 8, 10, 20, 10)) as memory:
            bench.main(["--memory", "--case", "maximum-ngram"])
        self.assertEqual(memory.call_args.args[1], 1)
        self.assertEqual(memory.call_args.kwargs["discovery"].max_n, 10)
        self.assertIn("Retained", out.getvalue())
        self.assertNotIn("Medians in ms", out.getvalue())

    def test_detailed_command(self):
        out = StringIO()
        with patch.object(bench, "_load_model"), redirect_stdout(out), \
                patch.object(bench, "prepare_run", return_value=self.submission):
            bench.main(["--detailed", "--case", "maximum-ngram", "--repeat", "1"])
        for label in (*STAGES, "2-10", "1.4.0"):
            self.assertIn(label, out.getvalue())
