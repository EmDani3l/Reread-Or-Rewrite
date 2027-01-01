"""Identify the similarity rules and the statistics used to produce the scores."""

from dataclasses import dataclass

from .statistics_version import StatisticsMetadata

SIMILARITY_VERSION = "1.1.0"


@dataclass(frozen=True, slots=True)
class SimilarityMetadata:
    statistics: StatisticsMetadata
    similarity_version: str = SIMILARITY_VERSION
