import numpy as np
import pytest
from scipy.stats import lognorm, norm

from battery_ml.evaluation import (
    coverage_curve,
    gaussian_interval,
    gaussian_nll,
    interval_score,
    score_gaussian,
    standardized_residuals,
)

LEVELS = (0.5, 0.8, 0.9, 0.95)


def lognormal_cells(n, sigma_true, seed):
    """Cycle life with log10(y) ~ N(mu, sigma_true**2), and the per-cell mu."""
    rng = np.random.default_rng(seed)
    mu = rng.uniform(2.5, 3.3, n)
    return 10 ** (mu + sigma_true * rng.standard_normal(n)), mu


def test_gaussian_interval_log_target():
    point, lower, upper = gaussian_interval([3.0], [0.1], 0.95)
    np.testing.assert_allclose(point, [1000.0])
    np.testing.assert_allclose([lower[0], upper[0]], 10 ** (3 + 1.959964 * 0.1 * np.array([-1, 1])), rtol=1e-6)


def test_gaussian_interval_cycle_target():
    point, lower, upper = gaussian_interval([800.0], [50.0], 0.9, log_target=False)
    np.testing.assert_allclose(point, [800.0])
    np.testing.assert_allclose([lower[0], upper[0]], 800 + 1.644854 * 50 * np.array([-1, 1]), rtol=1e-6)


@pytest.mark.parametrize("level", [0, 1, 95])
def test_gaussian_interval_rejects_bad_level(level):
    with pytest.raises(ValueError):
        gaussian_interval([3.0], [0.1], level)


def test_calibrated_predictions_score_as_calibrated():
    y, mu = lognormal_cells(20_000, 0.08, seed=0)
    sigma = np.full_like(mu, 0.08)
    np.testing.assert_allclose(coverage_curve(y, mu, sigma, LEVELS), LEVELS, atol=0.01)
    z = standardized_residuals(y, mu, sigma)
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1) < 0.02


def test_residuals_show_bias_and_narrow_intervals():
    y, mu = lognormal_cells(20_000, 0.08, seed=1)
    scores = score_gaussian(y, mu - 0.08, np.full_like(mu, 0.04), 0.95)  # one sigma low, half as wide
    assert scores["z_mean"] == pytest.approx(2.0, abs=0.05)  # in units of the predicted sigma
    assert scores["z_sd"] == pytest.approx(2.0, abs=0.05)
    assert scores["coverage"] < 0.6


def test_nll_is_the_density_in_cycles():
    y, mu, sigma = np.array([500.0, 1500.0]), np.array([2.8, 3.1]), np.array([0.05, 0.1])
    expected = -lognorm.logpdf(y, s=sigma * np.log(10), scale=10**mu).mean()
    assert gaussian_nll(y, mu, sigma) == pytest.approx(expected)
    expected = -norm.logpdf(y, loc=[520.0, 1400.0], scale=[40.0, 90.0]).mean()
    assert gaussian_nll(y, [520.0, 1400.0], [40.0, 90.0], log_target=False) == pytest.approx(expected)


def test_interval_score_penalizes_misses():
    # width 20 each; the second cell is 10 below its interval: 20 + 2 / 0.1 * 10 = 220
    assert interval_score([100, 200], [90, 210], [110, 230], 0.9) == pytest.approx(120.0)


def test_proper_scores_prefer_calibrated_over_overconfident():
    y, mu = lognormal_cells(5_000, 0.08, seed=2)
    calibrated = score_gaussian(y, mu, np.full_like(mu, 0.08), 0.95)
    overconfident = score_gaussian(y, mu, np.full_like(mu, 0.03), 0.95)
    assert overconfident["width"] < calibrated["width"]
    assert overconfident["nll"] > calibrated["nll"]
    assert overconfident["interval_score"] > calibrated["interval_score"]
