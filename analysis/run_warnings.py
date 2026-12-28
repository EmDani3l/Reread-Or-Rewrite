"""Supplement existing passage validation after the complete pipeline has run."""

from .passage import ProcessedPassage
from .validation import DEFAULT_LIMITS, Issue, ValidationLimits, passage_warnings


def _numerical_content_only(passage: ProcessedPassage) -> bool:
    """Check word overlap, ignoring the structural digits of numbered lists."""
    spans = passage.numerical_word_spans
    if not spans:
        return False
    markers = {marker.span.start for marker in passage.list_markers}
    seen_number = False
    i = 0
    for word in passage.words:
        if word.span.start in markers:
            continue
        while i < len(spans) and spans[i].end <= word.span.start:
            i += 1
        if i == len(spans) or spans[i].start >= word.span.end:
            return False
        seen_number = True
    return seen_number


def completed_passage_warnings(
    passage: ProcessedPassage,
    passage_number: int = 1,
    limits: ValidationLimits = DEFAULT_LIMITS,
) -> tuple[Issue, ...]:
    """Keep Phase 3.5E checks and add contextual warnings for finished passages."""
    warnings = list(passage_warnings(passage, passage_number, limits))
    for index, issue in enumerate(warnings):
        # Reclassify the generic warning only. Preserve all existing specific issues.
        if issue.code == "no_vocabulary" and _numerical_content_only(passage):
            warnings[index] = Issue(
                "numbers_only",
                "Only numbers were found. Number formatting is available, but vocabulary scores are N/A.",
                passage_number,
            )
    if (passage.punctuation_version and not passage.sentences
            and not any(issue.code == "no_sentences" for issue in warnings)):
        warnings.append(Issue(
            "no_sentences", "No eligible sentences. Sentence statistics are N/A.",
            passage_number,
        ))
    return tuple(warnings)
