"""Calculation settings belong to a result, independently of the display unit."""

from dataclasses import dataclass

from .lexical_diversity import DEFAULT_WINDOW_SIZE
from .ngrams import DiscoveryConfig
from .passage import ProcessedPassage
from .version import PreprocessingVersions

STATISTICS_VERSION = "1.3.0"


@dataclass(frozen=True)
class StatisticsMetadata:
    window_size: int = DEFAULT_WINDOW_SIZE
    preprocessing: PreprocessingVersions | None = None
    statistics_version: str = STATISTICS_VERSION
    discovery: DiscoveryConfig = DiscoveryConfig()

    def __post_init__(self) -> None:
        if not isinstance(self.discovery, DiscoveryConfig):
            raise ValueError("Expected a DiscoveryConfig.")
        if type(self.window_size) is not int or self.window_size < 1:
            raise ValueError("The MATTR window size must be a positive integer.")

    @classmethod
    def for_passage(cls, p: ProcessedPassage, window_size: int,
                    discovery: DiscoveryConfig = DiscoveryConfig()) -> "StatisticsMetadata":
        # Lightweight, hand-labelled passages may have no model information.
        complete = all((p.spacy_version, p.model_version, p.linguistic_version,
                        p.punctuation_version))
        return cls(window_size, PreprocessingVersions.from_passage(p) if complete else None,
                   discovery=discovery)
