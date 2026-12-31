"""Hand-written colour-rule baseline grader.

Uses only interpretable cues a human sorter might state: how green the
capsule is, how much of it is bleached, how much is dark (mould / split
seeds) and how plump it is. It is the honest yardstick for the MLP.
Note the dark rule also requires low greenness: deep-green premium
capsules have dark shaded edges, so darkness alone would reject them.
"""
from __future__ import annotations

import numpy as np

from .components import FEATURE_NAMES

_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def colour_rule_grade(features: np.ndarray) -> int:
    f = np.asarray(features, dtype=float)
    excess_green = f[_IDX["mean_excess_green"]]
    bleached = f[_IDX["bleached_frac"]]
    dark = f[_IDX["dark_frac"]]
    pale = f[_IDX["pale_frac"]]
    width = f[_IDX["width_est"]]
    if (dark > 0.12 and excess_green < 0.35) or bleached > 0.38:
        return 4
    if excess_green < 0.30 or width < 14.5:
        return 3
    if excess_green < 0.50 or pale > 0.25:
        return 2
    if excess_green < 0.66:
        return 1
    return 0


def colour_rule_predict(x: np.ndarray) -> np.ndarray:
    return np.array([colour_rule_grade(row) for row in np.asarray(x)],
                    dtype=int)
