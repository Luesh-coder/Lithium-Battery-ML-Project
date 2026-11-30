import numpy as np
import pytest

from battery_ml.evaluation import interval_coverage
from battery_ml.models.gaussian_process import fit_gp, kernel_summary, predict_interval
from battery_ml.models.intervals import gaussian_interval

# Expected: the irrelevant feature's length scale goes to its upper bound (switched off).
pytestmark = pytest.mark.filterwarnings("ignore:The optimal value found:sklearn.exceptions.ConvergenceWarning")

PARAMS = {
    "ard": True,
    "n_restarts": 2,
    "amplitude_bounds": [0.01, 100.0],
    "length_scale_bounds": [0.01, 1000.0],
    "noise_level": 0.1,
    "noise_level_bounds": [1e-4, 1.0],
}
NOISE = 0.03  # std of the scatter in log10 cycle life


def make_data(n, seed):
    """log10 cycle life is a smooth function of feature 0 plus Gaussian scatter.

    Feature 1 is irrelevant and on a much larger scale, so the GP has to standardize.
    """
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-2, 2, n), rng.normal(0, 100, n)])
    y_log = 2.9 + 0.3 * np.sin(X[:, 0]) + NOISE * rng.standard_normal(n)
    return X, y_log


@pytest.fixture(scope="module")
def fitted():
    X, y_log = make_data(60, seed=0)
    return X, y_log, fit_gp(X, y_log, PARAMS, seed=0)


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


def test_intervals_are_calibrated_on_new_cells(fitted):
    X, y_log, model = fitted
    X_new, y_log_new = make_data(500, seed=1)
    point, lower, upper = predict_interval(model, X_new, 0.95)
    y_new = 10**y_log_new

    assert 0.9 <= interval_coverage(y_new, lower, upper) <= 0.99
    assert np.all((lower < point) & (point < upper))
    rmse = np.sqrt(np.mean((point - y_new) ** 2))
    rmse_mean_only = np.sqrt(np.mean((10 ** y_log.mean() - y_new) ** 2))
    assert rmse < 0.3 * rmse_mean_only


def test_fits_scaler_on_given_cells_and_learns_noise(fitted):
    X, y_log, model = fitted
    np.testing.assert_allclose(model[0].mean_, X.mean(axis=0))

    # the predictive std includes the white noise, so it doesn't collapse at training cells
    _, std = model.predict(X, return_std=True)
    assert std.min() > 0.5 * NOISE

    summary = kernel_summary(model, ["signal", "irrelevant"])
    assert 0.5 * NOISE < np.sqrt(summary["noise_level"]) * y_log.std() < 2 * NOISE
    assert summary["length_scale[irrelevant]"] > 10 * summary["length_scale[signal]"]


def test_shared_length_scale_without_ard(fitted):
    X, y_log, _ = fitted
    model = fit_gp(X, y_log, {**PARAMS, "ard": False, "n_restarts": 0}, seed=0)
    summary = kernel_summary(model, ["signal", "irrelevant"])
    assert summary["length_scale[signal]"] == summary["length_scale[irrelevant]"]
    assert np.isfinite(summary["log_marginal_likelihood"])
