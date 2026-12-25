"""Run before spaCy, then review each passage after written words are known."""

import re
from dataclasses import dataclass

from .passage import ProcessedPassage


@dataclass(frozen=True)
class ValidationLimits:
    """Provisional caps. Character counts include spaces and line breaks."""

    max_passages: int = 6
    max_characters: int = 50_000
    max_total_characters: int = 150_000
    short_word_count: int = 25

    def __post_init__(self) -> None:
        if self.max_passages < 2:
            raise ValueError("A comparison needs at least two passages.")
        if min(self.max_characters, self.max_total_characters, self.short_word_count) < 1:
            raise ValueError("Character limits and the short-text threshold must be positive.")


DEFAULT_LIMITS = ValidationLimits()


@dataclass(frozen=True)
class Issue:
    """A passage number starts at 1. None means the whole run is affected."""

    code: str
    message: str
    passage_number: int | None = None


@dataclass(frozen=True)
class ValidationResult:
    errors: tuple[Issue, ...] = ()
    warnings: tuple[Issue, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not self.errors


def validate_passage(
    text: object, passage_number: int = 1, limits: ValidationLimits = DEFAULT_LIMITS
) -> Issue | None:
    """Return the first blocking problem in one text box, or None."""
    if not isinstance(text, str):
        return Issue("invalid_type", "Enter a passage as text.", passage_number)
    if len(text) > limits.max_characters:
        return Issue(
            "too_long",
            f"Shorten this passage to {limits.max_characters:,} characters or fewer.",
            passage_number,
        )
    if not text.strip():
        return Issue("empty", "Enter a passage in this box.", passage_number)

    # Keycap emojis such as 1️⃣ contain actual digit(s). Do not count it as text.
    # Some invisible Hangul fillers are also classified as Unicode letters.
    visible = re.sub(r"[0-9]\ufe0f?\u20e3|[\u115f\u1160\u3164\uffa0]", "", text)
    if not any(c.isalpha() or c.isdecimal() for c in visible):
        return Issue(
            "no_text", "Include at least one letter or digit.", passage_number
        )
    return None


def validate_run(
    texts: list[str] | tuple[str, ...], limits: ValidationLimits = DEFAULT_LIMITS
) -> ValidationResult:
    """Check the entire submission before loading or calling the language model."""
    if not isinstance(texts, (list, tuple)):
        return ValidationResult(errors=(Issue("invalid_run", "Use a list or tuple of passages."),))
    if not 2 <= len(texts) <= limits.max_passages:
        message = f"Submit between 2 and {limits.max_passages} passages."
        return ValidationResult(errors=(Issue("passage_count", message),))

    errors = []
    warnings = []
    first_seen = {}
    total = 0
    for number, text in enumerate(texts, start=1):
        if isinstance(text, str):
            total += len(text)
        error = validate_passage(text, number, limits)
        if error is not None:
            errors.append(error)
            continue

        # Exact equality preserves potentially meaningful formatting differences.
        if text in first_seen:
            warnings.append(Issue(
                "duplicate", f"This passage is identical to Text {first_seen[text]}.", number
            ))
        else:
            first_seen[text] = number

    if total > limits.max_total_characters:
        errors.append(Issue(
            "total_too_long",
            f"Reduce the combined length to {limits.max_total_characters:,} characters or fewer.",
        ))
    return ValidationResult(tuple(errors), tuple(warnings))


def _only_numbers(passage: ProcessedPassage) -> bool:
    """Check coverage by ordered spans. 'Forty three' is two words but one number."""
    if not passage.words or not passage.numbers:
        return False

    numbers = iter(passage.numbers)
    current = next(numbers)
    for word in passage.words:
        while current.span.end <= word.span.start:
            current = next(numbers, None)
            if current is None:
                return False
        if word.span.start < current.span.start or word.span.end > current.span.end:
            return False
    return True


def passage_warnings(
    passage: ProcessedPassage,
    passage_number: int = 1,
    limits: ValidationLimits = DEFAULT_LIMITS,
) -> tuple[Issue, ...]:
    """Call after word and number extraction. These issues never block a run."""
    warnings = []
    if passage.word_count < limits.short_word_count:
        warnings.append(Issue(
            "short",
            f"This passage has fewer than {limits.short_word_count} words. "
            "A small edit may change its scores considerably.",
            passage_number,
        ))

    if not passage.wording_terms:
        # Addresses can also be excluded, so an empty view alone isn't enough.
        if _only_numbers(passage):
            warnings.append(Issue(
                "numbers_only",
                "Only numbers were found. Number formatting is available, but vocabulary scores are N/A.",
                passage_number,
            ))
        else:
            warnings.append(Issue(
                "no_vocabulary", "No eligible vocabulary. Vocabulary scores are N/A.", passage_number
            ))
    elif not passage.content_terms:
        warnings.append(Issue(
            "no_content", "No content words remain. Content-word scores are N/A.", passage_number
        ))
    return tuple(warnings)