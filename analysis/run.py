"""Validate and prepare one ordered submission without persistence or scoring."""

from dataclasses import dataclass
from typing import cast

from .consistency import check_consistency
from .failure_context import operation
from .passage import ProcessedPassage
from .run_warnings import completed_passage_warnings
from .validation import DEFAULT_LIMITS, Issue, ValidationLimits, validate_run
from .version import PREPROCESSING_VERSION, PreprocessingVersions


class PreprocessingError(RuntimeError):
    """Safe public message. Use the chained cause only for internal debugging."""

    def __init__(self, passage_number: int) -> None:
        self.passage_number = passage_number
        super().__init__(f"Could not process Text {passage_number}. Please retry the comparison.")


@dataclass(frozen=True)
class ProcessedRun:
    passages: tuple[ProcessedPassage, ...]
    errors: tuple[Issue, ...]
    warnings: tuple[Issue, ...]
    versions: PreprocessingVersions | None

    @property
    def preprocessing_version(self) -> str:
        return self.versions.preprocessing if self.versions else PREPROCESSING_VERSION

    @property
    def is_valid(self) -> bool:
        return not self.errors and bool(self.passages)

    @property
    def passage_count(self) -> int:
        return len(self.passages)

    @property
    def total_word_count(self) -> int:
        return sum(p.word_count for p in self.passages)

    @property
    def total_character_count(self) -> int:
        return sum(len(p.original_text) for p in self.passages)

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)


def _prepare(text: str) -> ProcessedPassage:
    # Invalid submissions should not need spaCy or the English pipeline.
    from .preprocessing import prepare_passage

    return prepare_passage(text)


def prepare_run(
    texts: object, limits: ValidationLimits = DEFAULT_LIMITS, *, check: bool = False
) -> ProcessedRun:
    """Prepare each distinct original once. Repeated positions retain their own warnings."""
    submitted = tuple(texts) if isinstance(texts, list) else texts
    with operation("validation"):
        validation = validate_run(submitted, limits)
    if not validation.is_valid:
        return ProcessedRun((), validation.errors, validation.warnings, None)

    # validate_run has checked the collection and the type of every element.
    originals = cast(tuple[str, ...], submitted)
    cache: dict[str, ProcessedPassage] = {}
    passages: list[ProcessedPassage] = []
    warnings = list(validation.warnings)
    versions = None

    for number, text in enumerate(originals, start=1):
        try:
            if text not in cache:
                passage = _prepare(text)
                if passage.original_text != text:
                    raise ValueError("Processing changed the submitted text.")
                current = PreprocessingVersions.from_passage(passage)
                if versions is not None and versions != current:
                    raise ValueError("Inconsistent preprocessing versions within one run.")
                versions = current
                if check:
                    with operation("consistency", number):
                        check_consistency(passage, text)
                cache[text] = passage
            passage = cache[text]
            warnings.extend(completed_passage_warnings(passage, number, limits))
            passages.append(passage)
        except Exception as exc:
            raise PreprocessingError(number) from exc

    return ProcessedRun(tuple(passages), (), tuple(warnings), versions)
