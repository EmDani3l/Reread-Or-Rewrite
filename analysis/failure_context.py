"""Locate nested operations without changing the exceptions raised by strict callers."""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal

Stage = Literal["validation", "preprocessing", "statistics", "similarity", "assembly", "consistency"]


@dataclass(frozen=True, slots=True)
class Location:
    stage: Stage
    passage_number: int | None = None
    model: bool = False


# Only the innermost failed operation matters. No exception or text is retained.
_enabled: ContextVar[bool] = ContextVar("analysis_capture_failures", default=False)
_location: ContextVar[Location | None] = ContextVar("analysis_failure_location", default=None)


@contextmanager
def capture_location(enabled: bool) -> Iterator[None]:
    """Isolate nested and concurrent comparisons, including interruption paths."""
    active = _enabled.set(enabled)
    token = _location.set(None)
    try:
        yield
    finally:
        _location.reset(token)
        _enabled.reset(active)


def failed_location() -> Location | None:
    return _location.get()


@contextmanager
def _record(stage: Stage, passage_number: int | None = None, *, model: bool = False) -> Iterator[None]:
    """Keep the original exception and its chain intact."""
    try:
        yield
    except Exception:
        if _location.get() is None:
            _location.set(Location(stage, passage_number, model))
        raise


def operation(stage: Stage, passage_number: int | None = None, *, model: bool = False):
    if not _enabled.get():
        return nullcontext()
    return _record(stage, passage_number, model=model)
