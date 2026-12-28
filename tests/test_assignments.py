from math import inf, nextafter

import numpy as np
import pandas as pd
import pytest

from rheoscale.config import RheoscaleConfig
from rheoscale.data_structures import HistogramFactory, RheoScores
from rheoscale.policy.rheoscores import calculate_rheoscores, make_assignment


@pytest.fixture
def config():
    return RheoscaleConfig(
        "hand_calculated", WT_val=2.5, WT_error=0.25, min_val=0, max_val=4,
        error_val=0.25, number_of_bins=4, neutral_binsize=1,
    )


@pytest.mark.parametrize(
    "score_field, cutoff, assignment",
    [
        ("neutral_score", 0.7, "neutral"),
        ("toggle_score", 0.64, "toggle"),
        ("enhancing_score", 0.8, "enhancing"),
        ("weighted_rheostat_score", 0.5, "rheostat"),
    ],
)
def test_assignment_cutoff_is_inclusive(config, score_field, cutoff, assignment):
    scores = RheoScores(
        position="1", num_of_variants=5, histogram=None, average=0,
        neutral_score=0, toggle_score=0, enhancing_score=0, weighted_rheostat_score=0,
    )
    setattr(scores, score_field, cutoff)
    assert make_assignment(config, scores) == (assignment, False)

    setattr(scores, score_field, nextafter(cutoff, -inf))
    assert make_assignment(config, scores) == ("adverse", False)


def test_neutral_takes_priority_when_multiple_cutoffs_are_met(config):
    scores = RheoScores(
        position="1", num_of_variants=5, histogram=None,
        neutral_score=0.7, toggle_score=0.64, enhancing_score=0.8,
        weighted_rheostat_score=0.5,
    )
    assert make_assignment(config, scores) == ("neutral", False)


def test_minimum_variants_includes_wild_type(config):
    variants = pd.DataFrame({
        "Position": ["1"] * 3 + ["2"] * 4,
        "Value": [2.5] * 7,
        "Error": [0.25] * 7,
    })
    histogram_factory = HistogramFactory(np.array([0, 1, 2, 3, 4]), np.ones(4))

    results = calculate_rheoscores(config, variants, histogram_factory).set_index("position")

    assert results["num_of_variants"].to_dict() == {"1": 4, "2": 5}
    assert pd.isna(results.at["1", "assignment"])
    assert pd.isna(results.at["1", "neutral_score"])
    assert results.at["2", "assignment"] == "neutral"
    assert results.at["2", "neutral_score"] == 1
    assert results["flag"].tolist() == [False, False]
