import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

from battery_ml.data import SPLITS
from battery_ml.evaluation.plots import (
    SEVERSON_TABLE1,
    STYLE,
    plot_calibration,
    plot_intervals,
    plot_metric_bars,
    plot_predicted_vs_observed,
    plot_reference_scan,
    plot_scores_by_window,
    save_figure,
    uncertainty_label,
    window_label,
)
from battery_ml.evaluation import gaussian_interval


@pytest.fixture
def results():
    """Scores and predictions in the format written by train_baselines.py."""
    scores, predictions = [], []
    for fs in ("variance", "full"):
        for model, rmse in (("elastic_net", 120.0), ("gradient_boosting", 0.5)):
            for split in SPLITS:
                scores.append({"window": 100, "model": model, "split": split, "rmse": rmse, "mape": 12.0, "feature_set": fs})
                ids = pd.Index([f"{split}_a", f"{split}_b"], name="cell_id")
                predictions.append(
                    pd.DataFrame(
                        {"window": 100, "model": model, "split": split, "cycle_life": [500.0, 1000.0],
                         "predicted": [550.0, 0.0], "feature_set": fs},
                        index=ids,
                    )
                )
    return pd.DataFrame(scores), pd.concat(predictions)


def test_figures_render_and_save(results, tmp_path):
    scores, predictions = results
    with mpl.rc_context(STYLE):
        figures = {
            "rmse": plot_metric_bars(scores, "rmse", "RMSE", SEVERSON_TABLE1),
            "mape": plot_metric_bars(scores, "mape", "MAPE"),
            "pred_vs_obs": plot_predicted_vs_observed(predictions, scores, "Predicted vs observed"),
        }
        for name, fig in figures.items():
            save_figure(fig, tmp_path / name)
    for name in figures:
        assert (tmp_path / f"{name}.png").stat().st_size > 0
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0


@pytest.fixture
def uncertainty_predictions():
    """Per-cell output in the format written by run_uncertainty.py (with mu and sigma)."""
    rng = np.random.default_rng(0)
    frames = []
    for model, sigma in (("gp_variance", 0.08), ("gp_full", 0.03)):
        for split in SPLITS:
            ids = pd.Index([f"{split}_{i}" for i in range(20)], name="cell_id")
            mu = rng.uniform(2.5, 3.3, 20)
            y = 10 ** (mu + 0.08 * rng.standard_normal(20))
            point, lower, upper = gaussian_interval(mu, np.full(20, sigma), 0.95)
            frames.append(pd.DataFrame({"window": 100, "model": model, "split": split, "cycle_life": y,
                                        "predicted": point, "lower": lower, "upper": upper, "mu": mu,
                                        "sigma": sigma}, index=ids))
    return pd.concat(frames)


def test_uncertainty_figures_render_and_save(uncertainty_predictions, tmp_path):
    with mpl.rc_context(STYLE):
        figures = {
            "calibration": plot_calibration(uncertainty_predictions, "Calibration"),
            "intervals": plot_intervals(uncertainty_predictions, "Intervals"),
        }
        for name, fig in figures.items():
            save_figure(fig, tmp_path / name)
    for name in figures:
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_uncertainty_labels():
    assert uncertainty_label("gp_full") == "GP, full features"
    assert uncertainty_label("deep_ensemble_full") == "Ensemble, curves + full"
    assert uncertainty_label("deep_ensemble_curves") == "Ensemble, curves only"
    assert uncertainty_label("something_else") == "something_else"


def test_window_figures_render_and_save(tmp_path):
    rng = np.random.default_rng(0)
    scan = pd.DataFrame(
        [{"window": w, "last": w, "ref": ref, "cv_rmse": 150 + (ref - w / 3) ** 2,
          "excess_mse": (ref - w / 3) ** 2, "excess_se": 40.0, "r": -0.9}
         for w in (100, 10) for ref in range(2, w)]
    )
    rows = []
    for method in ("elastic_net", "gp", "deep_ensemble"):
        for fs in ("variance", "full"):
            for window in (100, 50, 20, 10):
                for split in SPLITS:
                    sd = 0.02 if method == "deep_ensemble" else np.nan
                    rows.append({"method": method, "feature_set": fs, "window": window, "split": split,
                                 "value": rng.uniform(0.8, 1.0), "sd": sd})
    scores = pd.DataFrame(rows)
    with mpl.rc_context(STYLE):
        figures = {
            "scan": plot_reference_scan(scan, {100: 10, 10: 2}, "Reference scan"),
            "scan_with_constant": plot_reference_scan(scan, {100: 10, 10: 2}, "Reference scan", constant=200.0),
            "coverage": plot_scores_by_window(scores, "Coverage", "Coverage", reference=0.95, percent=True,
                                              sd_label="SD over 3 runs"),
            "one_window": plot_scores_by_window(scores[scores["window"] == 100], "RMSE", "RMSE (cycles)"),
        }
        for name, fig in figures.items():
            save_figure(fig, tmp_path / name)
    for name in figures:
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_window_labels():
    assert window_label("elastic_net", "full") == "Elastic net, full features"
    assert window_label("gp", "variance") == "GP, variance features"
    assert window_label("deep_ensemble", "discharge") == "Ensemble, curves + discharge"
