"""Model-independent Phase 7C examples built with the real analysis stages."""

from unittest.mock import patch

from analysis.analysis_config import DEFAULT_CONFIG
from analysis.pipeline import compare

if __package__:
    from .test_analysis_pipeline import annotated
else:
    from test_analysis_pipeline import annotated


TEXTS = ("Cats chase mice.", "Cats chase birds.", "Cats chase mice.")


def completed(texts=TEXTS, *, config=DEFAULT_CONFIG, prepare=annotated):
    with patch("analysis.run._prepare", side_effect=prepare):
        outcome = compare(texts, config=config)
    assert outcome.result is not None, outcome.errors
    return outcome.result
