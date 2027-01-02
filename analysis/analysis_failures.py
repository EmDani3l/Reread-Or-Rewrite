"""Public failure descriptions. Never copy exception text, arguments or tracebacks."""

from dataclasses import dataclass, field
from typing import Literal

from .analysis_version import ANALYSIS_VERSION
from .failure_context import Location, Stage
from .validation import DEFAULT_LIMITS

FailureCode = Literal[
    "validation_failed", "preprocessing_failed", "model_unavailable", "statistics_failed",
    "similarity_failed", "assembly_failed", "consistency_failed", "temporary_failure",
    "unexpected_failure",
]

_DEFAULTS: dict[Stage, FailureCode] = {
    "validation": "validation_failed",
    "preprocessing": "preprocessing_failed",
    "statistics": "statistics_failed",
    "similarity": "similarity_failed",
    "assembly": "assembly_failed",
    "consistency": "consistency_failed",
}

_MESSAGES: dict[FailureCode, str] = {
    "validation_failed": "The comparison inputs could not be checked.",
    "preprocessing_failed": "The passages could not be processed.",
    "model_unavailable": "The English language model is unavailable.",
    "statistics_failed": "The writing statistics could not be calculated.",
    "similarity_failed": "The similarity scores could not be calculated.",
    "assembly_failed": "The comparison result could not be assembled.",
    "consistency_failed": "The comparison failed an internal consistency check.",
    "temporary_failure": "Analysis was temporarily interrupted. Please try again.",
    "unexpected_failure": "The comparison could not be completed.",
}


class TemporaryAnalysisError(RuntimeError):
    """A component has positively identified a transient condition."""


# Never trust arbitrary class names. A dynamically generated name can contain user text.
_KINDS = (TemporaryAnalysisError, TimeoutError, FileNotFoundError, ModuleNotFoundError,
          ImportError, OSError, TypeError, ValueError, ArithmeticError, LookupError,
          AttributeError, AssertionError, RuntimeError, Exception)


@dataclass(frozen=True, slots=True)
class AnalysisFailure:
    code: FailureCode
    stage: Stage
    passage_number: int | None = None
    exception_type: str = field(default="Exception", repr=False)

    def __post_init__(self) -> None:
        if type(self.stage) is not str or self.stage not in _DEFAULTS:
            raise ValueError("Unknown analysis stage.")
        if type(self.code) is not str or self.code not in _MESSAGES:
            raise ValueError("Unknown analysis failure code.")
        if self.code == "model_unavailable":
            if self.stage != "preprocessing":
                raise ValueError("The model is loaded during preprocessing.")
        elif self.code == "temporary_failure":
            if self.stage == "consistency":
                raise ValueError("A failed consistency check is not a temporary failure.")
        elif self.code != "unexpected_failure" and self.code != _DEFAULTS[self.stage]:
            raise ValueError("Failure code and stage disagree.")
        if self.passage_number is not None:
            if (type(self.passage_number) is not int
                    or not 1 <= self.passage_number <= DEFAULT_LIMITS.max_passages
                    or self.stage not in ("preprocessing", "statistics", "consistency")
                    or self.code == "model_unavailable"):
                raise ValueError("Invalid passage position for this failure.")
        if type(self.exception_type) is not str or self.exception_type not in {t.__name__ for t in _KINDS}:
            raise ValueError("Unsupported diagnostic category.")

    @property
    def message(self) -> str:
        if self.passage_number is not None:
            if self.code == "preprocessing_failed":
                return f"Text {self.passage_number} could not be processed."
            if self.code == "statistics_failed":
                return f"Statistics could not be calculated for Text {self.passage_number}."
        return _MESSAGES[self.code]

    @property
    def retryable(self) -> bool:
        return self.code == "temporary_failure"

    def diagnostics(self) -> dict[str, str | int | None]:
        """Return only fixed identifiers and a one-based position, ready for optional logging."""
        return {"code": self.code, "stage": self.stage, "passage_number": self.passage_number,
                "exception_type": self.exception_type, "analysis_version": ANALYSIS_VERSION}


def describe_failure(error: Exception, location: Location | None, stage: Stage,
                     passage_number: int | None = None) -> AnalysisFailure:
    """Classify by operation and explicit causes, never by matching message text."""
    if location is not None:
        stage = location.stage
        if location.passage_number is not None:
            passage_number = location.passage_number

    # Only follow explicit chaining. Ignore unrelated exceptions from a caller's except block.
    seen: set[int] = set()
    current = error
    temporary = False
    while id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (MemoryError, RecursionError)):
            raise current
        if isinstance(current, (TemporaryAnalysisError, TimeoutError)):
            temporary = True
        cause = current.__cause__
        if not isinstance(cause, Exception):
            break
        current = cause
    kind = next(t.__name__ for t in _KINDS if isinstance(current, t))
    if (type(passage_number) is not int or not 1 <= passage_number <= DEFAULT_LIMITS.max_passages
            or stage not in ("preprocessing", "statistics", "consistency")
            or (location is not None and location.model)):
        passage_number = None
    code = _DEFAULTS[stage]
    if stage == "consistency":
        code = "consistency_failed"
    elif temporary:
        code = "temporary_failure"
    elif location is not None and location.model:
        code = "model_unavailable"
    elif isinstance(current, (AssertionError, AttributeError)):
        code = "unexpected_failure"
    return AnalysisFailure(code, stage, passage_number, kind)
