"""Evaluation metrics from the proposal. All inputs are in cycles, not log cycles."""

import numpy as np


def rmse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred):
    """Mean absolute percentage error, in percent."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(100 * np.mean(np.abs((y_true - y_pred) / y_true)))


def interval_coverage(y_true, lower, upper):
    """Prediction-interval coverage probability: fraction of targets inside [lower, upper]."""
    y_true = np.asarray(y_true, float)
    return float(np.mean((y_true >= np.asarray(lower)) & (y_true <= np.asarray(upper))))


def interval_width(lower, upper):
    """Mean prediction-interval width, in cycles."""
    return float(np.mean(np.asarray(upper, float) - np.asarray(lower, float)))


def interval_score(y_true, lower, upper, level):
    """Mean interval (Winkler) score in cycles [4]; lower is better.

    Each cell scores the interval width plus 2 / (1 - level) times how far its cycle life
    falls outside. It is a proper score, so a narrower interval only scores better if
    coverage holds.
    """
    y, lower, upper = (np.asarray(a, float) for a in (y_true, lower, upper))
    miss = np.maximum(lower - y, 0) + np.maximum(y - upper, 0)
    return float(np.mean(upper - lower + 2 / (1 - level) * miss))


def score_point(y_true, y_pred):
    return {"rmse": rmse(y_true, y_pred), "mape": mape(y_true, y_pred)}


def score_intervals(y_true, y_pred, lower, upper, level):
    """Point scores plus coverage, mean width and interval score of the interval at `level`."""
    return {
        **score_point(y_true, y_pred),
        "coverage": interval_coverage(y_true, lower, upper),
        "width": interval_width(lower, upper),
        "interval_score": interval_score(y_true, lower, upper, level),
    }
