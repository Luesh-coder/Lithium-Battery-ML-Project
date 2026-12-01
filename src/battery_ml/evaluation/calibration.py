"""Scores for Gaussian predictive distributions (the GP and the deep ensemble [3]).

Each model predicts N(mu, sigma**2) per cell over its target, log10(cycle life) when
features.log_target is true. Scoring that distribution, not only its 95% interval, is what
makes the two methods comparable:

- standardized residuals z = (target(y) - mu) / sigma. Their mean is the bias in units of
  sigma (positive: cells outlive the prediction). Their SD is about 1 when the intervals
  have the right width; above 1 they are too narrow, below 1 too wide.
- coverage_curve: observed coverage of the central interval at several nominal levels.
- gaussian_nll and interval_score: proper scores [4], so a narrower interval only scores
  better if it is still right.
"""

import numpy as np
from scipy.stats import norm

from .metrics import score_intervals


def _to_target(y, log_target):
    y = np.asarray(y, float)
    return np.log10(y) if log_target else y


def gaussian_interval(mu, sigma, level, log_target=True):
    """Central interval of N(mu, sigma**2) with probability `level`, as (point, lower, upper) in cycles.

    With log_target the Gaussian is over log10(cycle life) and every value is mapped back
    with 10 ** x. The map is monotone, so the bounds keep their coverage, and the point
    (10 ** mu) is the median in cycles, the same back-transform the baselines use.
    """
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1); got {level}")
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    z = norm.ppf(0.5 + level / 2)
    bounds = (mu, mu - z * sigma, mu + z * sigma)
    return tuple(10**b for b in bounds) if log_target else bounds


def standardized_residuals(y_true, mu, sigma, log_target=True):
    """z = (target(y) - mu) / sigma per cell; y_true is in cycles."""
    return (_to_target(y_true, log_target) - np.asarray(mu, float)) / np.asarray(sigma, float)


def coverage_curve(y_true, mu, sigma, levels, log_target=True):
    """Observed coverage of the central interval at each nominal level (calibrated: equal)."""
    z = np.abs(standardized_residuals(y_true, mu, sigma, log_target))
    return np.array([np.mean(z <= norm.ppf(0.5 + level / 2)) for level in levels])


def gaussian_nll(y_true, mu, sigma, log_target=True):
    """Mean negative log-likelihood (nats) of the observed cycle life, as a density in cycles.

    With log_target the predictive density in cycles is log-normal, so the change of
    variables adds log(y ln 10) per cell. That term is the same for every model scored on
    the same cells, so it never changes a ranking. Lower is better.
    """
    sigma = np.asarray(sigma, float)
    z = standardized_residuals(y_true, mu, sigma, log_target)
    nll = 0.5 * np.log(2 * np.pi * sigma**2) + 0.5 * z**2
    if log_target:
        nll = nll + np.log(np.asarray(y_true, float) * np.log(10))
    return float(np.mean(nll))


def score_gaussian(y_true, mu, sigma, level, log_target=True):
    """Every score for one split: RMSE and MAPE of the median, the interval at `level`
    (coverage, width, interval score), NLL, and the mean and SD of z."""
    point, lower, upper = gaussian_interval(mu, sigma, level, log_target)
    z = standardized_residuals(y_true, mu, sigma, log_target)
    return {
        **score_intervals(y_true, point, lower, upper, level),
        "nll": gaussian_nll(y_true, mu, sigma, log_target),
        "z_mean": float(np.mean(z)),
        "z_sd": float(np.std(z)),
    }
