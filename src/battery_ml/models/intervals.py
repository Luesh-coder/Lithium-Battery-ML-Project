"""Gaussian prediction intervals, shared by the Gaussian process and the deep ensemble [3]."""

import numpy as np
from scipy.stats import norm


def gaussian_interval(mean, std, level, log_target=True):
    """Central interval of N(mean, std**2) with probability `level`, as (point, lower, upper) in cycles.

    With log_target the Gaussian is over log10(cycle life) and every value is mapped back
    with 10 ** x. The map is monotone, so the bounds keep their coverage, and the point
    (10 ** mean) is the median in cycles, the same back-transform the baselines use.
    """
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1); got {level}")
    mean, std = np.asarray(mean, float), np.asarray(std, float)
    z = norm.ppf(0.5 + level / 2)
    bounds = (mean, mean - z * std, mean + z * std)
    return tuple(10**b for b in bounds) if log_target else bounds
