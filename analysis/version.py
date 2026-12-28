"""Version identifiers for preprocessing. Metric formulas are versioned separately."""

from dataclasses import dataclass

from .passage import ProcessedPassage

PREPROCESSING_VERSION = "1.0.0"


@dataclass(frozen=True)
class PreprocessingVersions:
    spacy: str
    model: str
    linguistic: str
    punctuation: str
    preprocessing: str = PREPROCESSING_VERSION

    @classmethod
    def from_passage(cls, passage: ProcessedPassage) -> "PreprocessingVersions":
        components = (
            passage.spacy_version,
            passage.model_version,
            passage.linguistic_version,
            passage.punctuation_version,
        )
        if not all(components):
            raise ValueError("A completed passage must identify every preprocessing component.")
        return cls(*components)
