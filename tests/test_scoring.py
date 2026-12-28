from math import sqrt

import numpy as np
import pandas as pd
import pytest

from rheoscale.analysis.rheo_scoring import compute_all_rheo_scores
from rheoscale.config import RheoscaleConfig
from rheoscale.data_structures import HistogramFactory


@pytest.mark.parametrize(
    "dead_extremum, weights, values, counts, toggle, weighted, average, st_dev",
    [
        ("Min", [1, 2, 1, 2], [0, 0.5, 3, 4], [2, 0, 0, 2], 2 / 4, 4 / 6, 15 / 8, sqrt(179 / 48)),
        ("Max", [3, 2, 1, 1], [0, 0.5, 2.5, 4], [2, 0, 1, 1], 1 / 4, 5 / 7, 7 / 4, sqrt(41 / 12)),
    ],
)
def test_histogram_and_rheostat_scores(
    dead_extremum, weights, values, counts, toggle, weighted, average, st_dev,
):
    config = RheoscaleConfig(
        "hand_calculated", WT_val=2.5, WT_error=0.25, min_val=0, max_val=4,
        number_of_bins=4, neutral_binsize=1, dead_extremum=dead_extremum,
    )
    edges = np.array([0, 1, 2, 3, 4])
    histogram_factory = HistogramFactory(edges, np.array(weights))
    variants = pd.DataFrame({"Value": values, "Error": 0.25})

    scores = compute_all_rheo_scores("1", config, variants, histogram_factory)

    np.testing.assert_array_equal(scores.histogram.counts, counts)
    np.testing.assert_array_equal(scores.histogram.weights, weights)
    np.testing.assert_array_equal(scores.histogram.bin_edges, edges)
    assert scores.num_of_variants == 5
    assert scores.toggle_score == pytest.approx(toggle, abs=1e-12, rel=0)
    # The WT bin contributes once, whether it is empty or already occupied.
    assert scores.rheostat_score == pytest.approx(3 / 4, abs=1e-12, rel=0)
    assert scores.weighted_rheostat_score == pytest.approx(weighted, abs=1e-12, rel=0)
    assert scores.average == pytest.approx(average, abs=1e-12, rel=0)
    assert scores.st_dev == pytest.approx(st_dev, abs=1e-12, rel=0)


@pytest.mark.parametrize("dead_extremum, enhancing", [("Min", 2 / 7), ("Max", 1 / 7)])
def test_values_on_neutral_window_boundaries(dead_extremum, enhancing):
    config = RheoscaleConfig(
        "hand_calculated", WT_val=2.5, WT_error=0.25, min_val=0, max_val=4,
        number_of_bins=4, neutral_binsize=1, dead_extremum=dead_extremum,
    )
    variants = pd.DataFrame({"Value": [1.5, 2, 2.5, 2.75, 3, 3.5, 4], "Error": 0.25})
    histogram_factory = HistogramFactory(np.array([0, 1, 2, 3, 4]), np.ones(4))

    scores = compute_all_rheo_scores("1", config, variants, histogram_factory)

    # WT +/- 0.5 is excluded from both neutral and enhancing counts.
    assert scores.neutral_score == pytest.approx(2 / 7, abs=1e-12, rel=0)
    assert scores.enhancing_score == pytest.approx(enhancing, abs=1e-12, rel=0)
