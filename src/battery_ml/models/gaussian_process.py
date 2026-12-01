"""Gaussian process regression with prediction intervals (Weeks 5-6).

A GP on the Severson features [1], fit in log10(cycle life) space like the elastic net,
with the kernel

    amplitude * RBF(one length scale per feature) + WhiteKernel(noise level)

on standardized features. The RBF term is a smooth function of the features, and the white
noise is the cell-to-cell scatter they don't explain. normalize_y standardizes the target,
so the amplitude and noise level are in units of its variance. Every kernel hyperparameter
is fit by maximizing the marginal likelihood of the training cells, so there is no separate
hyperparameter search. The predictive standard deviation includes the white noise, so the
intervals are for a new cell's cycle life, not only for the mean function.
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from battery_ml.evaluation.calibration import gaussian_interval


def make_kernel(n_features, params):
    """amplitude * RBF + white noise, with the starting values and bounds from the config."""
    length_scale = np.ones(n_features) if params["ard"] else 1.0
    smooth = ConstantKernel(1.0, tuple(params["amplitude_bounds"])) * RBF(
        length_scale, tuple(params["length_scale_bounds"])
    )
    return smooth + WhiteKernel(params["noise_level"], tuple(params["noise_level_bounds"]))


def fit_gp(X, y, params, seed):
    """Fit the GP on standardized X; y is log10 cycle life when features.log_target is true.

    The feature scaler is fit here as well, so pass the training cells only. A length scale
    that ends at its upper bound is ARD switching a feature off; that is expected and
    kernel_summary reports it, so only that warning is silenced (noise at a bound still warns).
    """
    gp = GaussianProcessRegressor(
        kernel=make_kernel(np.shape(X)[1], params),
        normalize_y=True,
        n_restarts_optimizer=params["n_restarts"],
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The optimal value found for dimension \d+ of parameter k1__k2__length_scale is close "
            r"to the specified upper bound",
            category=ConvergenceWarning,
        )
        return make_pipeline(StandardScaler(), gp).fit(X, y)


def predict_gaussian(model, X):
    """Predictive (mu, sigma) per cell over the target (log10 cycle life by default)."""
    return model.predict(X, return_std=True)


def predict_interval(model, X, level, log_target=True):
    """Return (point, lower, upper) in cycles for a central interval at the given level."""
    return gaussian_interval(*predict_gaussian(model, X), level, log_target)


def kernel_summary(model, feature_names):
    """Fitted hyperparameters and log marginal likelihood, as a flat dict.

    A length scale near its upper bound means the GP has switched that feature off.
    """
    gp = model[-1]
    smooth, white = gp.kernel_.k1, gp.kernel_.k2
    length_scales = np.broadcast_to(smooth.k2.length_scale, len(feature_names))
    return {
        "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_),
        "amplitude": float(smooth.k1.constant_value),
        "noise_level": float(white.noise_level),
        **{f"length_scale[{name}]": float(ls) for name, ls in zip(feature_names, length_scales)},
    }
