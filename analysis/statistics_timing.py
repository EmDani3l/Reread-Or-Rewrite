"""Optional timing hooks for the real statistics pipeline, scoped to this context."""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from time import perf_counter

STAGES = ("Basic", "Grammar", "Predefined", "Discovery", "Comparison")
_active: ContextVar[dict[str, float] | None] = ContextVar("statistics_times", default=None)


@contextmanager
def collect_timings() -> Iterator[dict[str, float]]:
    """Accumulate seconds across distinct passages. Restore an outer timer on exit."""
    elapsed = dict.fromkeys(STAGES, 0.0)
    token = _active.set(elapsed)
    try:
        yield elapsed
    finally:
        _active.reset(token)


@contextmanager
def _measure(elapsed: dict[str, float], name: str) -> Iterator[None]:
    start = perf_counter()
    try:
        yield
    finally:
        elapsed[name] += perf_counter() - start


def stage(name: str):
    """Ordinary calls read no clock and store no timing information."""
    elapsed = _active.get()
    return nullcontext() if elapsed is None else _measure(elapsed, name)
