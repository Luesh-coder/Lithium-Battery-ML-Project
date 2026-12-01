"""Step 4 (Weeks 5-6): prediction intervals from a Gaussian process and deep ensembles.

    python scripts/run_uncertainty.py                                # GP, every window and feature set
    python scripts/run_uncertainty.py --windows 100 --feature-sets variance full

Each method is fit on the train split only and predicts a Gaussian N(mu, sigma**2) over
log10 cycle life for every cell. battery_ml.evaluation.score_gaussian scores it on all
three splits: RMSE and MAPE of the median; coverage, mean width (cycles) and interval score
of the central interval at uncertainty.interval_level; NLL; and the mean and SD of the
standardized residuals z (bias and calibration of the spread).

Outputs, with <name> = gp_<feature set>:
    results/metrics/<name>.csv              window, model, split, rmse, mape, coverage, width,
                                            interval_score, nll, z_mean, z_sd
    results/metrics/<name>_predictions.csv  per cell: median and interval in cycles, mu and sigma
    results/metrics/<name>_kernel.csv       fitted GP hyperparameters per window

Plot them with scripts/plot_uncertainty.py. The deep ensemble
(battery_ml.models.deep_ensemble) is not implemented yet.
"""

import argparse

import numpy as np
import pandas as pd

from battery_ml.config import load_config
from battery_ml.data import SPLITS, load_cells, severson_splits
from battery_ml.evaluation import gaussian_interval, score_gaussian
from battery_ml.features import FEATURE_SETS, build_feature_table
from battery_ml.models.gaussian_process import fit_gp, kernel_summary, predict_gaussian

METHODS = ("gp", "deep_ensemble")
SCORE_COLUMNS = ["rmse", "coverage", "width", "interval_score", "nll", "z_mean", "z_sd"]


def gaussian_predictions(window, name, split, y, mu, sigma, level, log_target):
    """Per-cell rows: cycle life, median and interval in cycles, and the Gaussian itself."""
    point, lower, upper = gaussian_interval(mu, sigma, level, log_target)
    return pd.DataFrame(
        {
            "window": window,
            "model": name,
            "split": split,
            "cycle_life": y,
            "predicted": point,
            "lower": lower,
            "upper": upper,
            "mu": mu,
            "sigma": sigma,
        },
        index=y.index,
    )


def run_gp(cfg, cells, splits, feature_set, windows):
    """Fit and score the GP on one Severson feature set for each window."""
    name = f"gp_{feature_set}"
    level = cfg["uncertainty"]["interval_level"]
    log_target = cfg["features"]["log_target"]
    scores, predictions, kernels = [], [], []
    for window in windows:
        ref, last = cfg["windows"][window]["ref"], cfg["windows"][window]["last"]
        data = {split: build_feature_table(cells, splits[split], feature_set, ref, last) for split in SPLITS}

        X_train, y_train = data["train"]
        target = np.log10(y_train) if log_target else y_train
        model = fit_gp(X_train, target, cfg["gaussian_process"], cfg["seed"])
        kernels.append({"window": window, **kernel_summary(model, X_train.columns)})

        for split, (X, y) in data.items():
            mu, sigma = predict_gaussian(model, X)
            scores.append(
                {"window": window, "model": name, "split": split, **score_gaussian(y, mu, sigma, level, log_target)}
            )
            predictions.append(gaussian_predictions(window, name, split, y, mu, sigma, level, log_target))
    return name, pd.DataFrame(scores), pd.concat(predictions).rename_axis("cell_id"), pd.DataFrame(kernels)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--windows", type=int, nargs="+", default=None, help="e.g. 100 50 20 10")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=["gp"])
    parser.add_argument(
        "--feature-sets",
        choices=FEATURE_SETS,
        nargs="+",
        default=None,
        help="Severson feature sets for the GP (default: gaussian_process.feature_sets in the config)",
    )
    args = parser.parse_args()
    if "deep_ensemble" in args.methods:
        raise NotImplementedError("the deep ensemble is not implemented yet; run with --methods gp")

    cfg = load_config(args.config)
    windows = args.windows or list(cfg["windows"])
    feature_sets = args.feature_sets or cfg["gaussian_process"]["feature_sets"]
    level = cfg["uncertainty"]["interval_level"]

    cells = load_cells(cfg["paths"]["preprocessed_dir"] / cfg["data"]["output_file"])
    splits = severson_splits(cells)
    out_dir = cfg["paths"]["results_dir"] / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    for feature_set in feature_sets:
        name, scores, predictions, kernels = run_gp(cfg, cells, splits, feature_set, windows)
        scores.to_csv(out_dir / f"{name}.csv", index=False)
        predictions.to_csv(out_dir / f"{name}_predictions.csv")
        kernels.to_csv(out_dir / f"{name}_kernel.csv", index=False)

        table = scores.set_index(["window", "split"])[SCORE_COLUMNS].sort_index(ascending=[False, True])
        print(f"\n{name}  (RMSE, width and interval score in cycles; {level:.0%} interval; NLL in nats)")
        print(table.round(2).to_string())
        print(f"fitted kernel:\n{kernels.set_index('window').T.to_string(float_format='{:.3g}'.format)}")


if __name__ == "__main__":
    main()
