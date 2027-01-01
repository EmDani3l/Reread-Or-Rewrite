"""Settings that affect admission, warnings or measurements for one comparison."""

from dataclasses import dataclass

from .lexical_diversity import DEFAULT_WINDOW_SIZE
from .ngrams import DiscoveryConfig
from .validation import DEFAULT_LIMITS, ValidationLimits


@dataclass(frozen=True, slots=True, kw_only=True)
class AnalysisConfig:
    limits: ValidationLimits = DEFAULT_LIMITS
    window_size: int = DEFAULT_WINDOW_SIZE
    discovery: DiscoveryConfig = DiscoveryConfig()

    def __post_init__(self) -> None:
        if not isinstance(self.limits, ValidationLimits):
            raise TypeError("Expected ValidationLimits.")
        if not isinstance(self.discovery, DiscoveryConfig):
            raise TypeError("Expected DiscoveryConfig.")
        if type(self.window_size) is not int or self.window_size < 1:
            raise ValueError("The MATTR window must be a positive integer.")

        limits = self.limits
        values = (limits.max_passages, limits.max_characters,
                  limits.max_total_characters, limits.short_word_count)
        if any(type(value) is not int or value < 1 for value in values):
            raise ValueError("Validation limits must be positive integers.")
        # The existing pair generator also enforces this ceiling.
        if not 2 <= limits.max_passages <= DEFAULT_LIMITS.max_passages:
            raise ValueError(f"Choose a passage limit between 2 and {DEFAULT_LIMITS.max_passages}.")


DEFAULT_CONFIG = AnalysisConfig()
