"""Identify the analytical behaviour independently of any future storage schema."""

from dataclasses import dataclass, field

from .analysis_config import AnalysisConfig
from .similarity_version import SimilarityMetadata
from .statistics_version import StatisticsMetadata
from .version import PREPROCESSING_VERSION, PreprocessingVersions

ANALYSIS_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class AnalysisMetadata:
    """Retain the original metadata chain and the settings used for this submission."""

    config: AnalysisConfig
    similarity: SimilarityMetadata
    analysis_version: str = field(default=ANALYSIS_VERSION, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, AnalysisConfig) or not isinstance(self.similarity, SimilarityMetadata):
            raise TypeError("Expected an analysis configuration and similarity metadata.")
        if not isinstance(self.statistics, StatisticsMetadata):
            raise TypeError("Expected statistics metadata.")
        versions = self.preprocessing
        if versions.preprocessing != PREPROCESSING_VERSION or not all(
            isinstance(v, str) and v.strip()
            for v in (versions.spacy, versions.model, versions.linguistic, versions.punctuation)
        ):
            raise ValueError("Invalid preprocessing versions.")
        expected = StatisticsMetadata(self.config.window_size, versions, discovery=self.config.discovery)
        if self.similarity != SimilarityMetadata(expected):
            raise ValueError("Component versions or calculation settings disagree.")

    @property
    def statistics(self) -> StatisticsMetadata:
        return self.similarity.statistics

    @property
    def preprocessing(self) -> PreprocessingVersions:
        versions = self.statistics.preprocessing
        if not isinstance(versions, PreprocessingVersions):
            raise ValueError("A completed analysis requires preprocessing versions.")
        return versions

    @property
    def preprocessing_version(self) -> str:
        return self.preprocessing.preprocessing

    @property
    def statistics_version(self) -> str:
        return self.statistics.statistics_version

    @property
    def similarity_version(self) -> str:
        return self.similarity.similarity_version
