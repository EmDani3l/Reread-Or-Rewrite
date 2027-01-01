"""Opt-in timings for the existing scorer. No clock reads outside an active context."""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from time import perf_counter

STAGES = ("VocabIndex", "VocabScore", "PhraseVec", "PhraseScore")
_active: ContextVar[dict[str, float] | None] = ContextVar("similarity_times", default=None)


@contextmanager
def collect_timings() -> Iterator[dict[str, float]]:
    """Accumulate seconds across one or more calls. Report exclusive phrase times."""
    elapsed = dict.fromkeys(STAGES, 0.0)
    token = _active.set(elapsed)
    try:
        yield elapsed
    finally:
        _active.reset(token)
        # Vector construction occurs on cache misses inside the phrase scoring loop.
        elapsed["PhraseScore"] -= elapsed["PhraseVec"]


@contextmanager
def _measure(elapsed: dict[str, float], name: str) -> Iterator[None]:
    start = perf_counter()
    try:
        yield
    finally:
        elapsed[name] += perf_counter() - start


def stage(name: str):
    elapsed = _active.get()
    return nullcontext() if elapsed is None else _measure(elapsed, name)
