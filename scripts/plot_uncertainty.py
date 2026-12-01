"""Compare the prediction intervals from run_uncertainty.py: a table and two figures.

    python scripts/plot_uncertainty.py                         # 100-cycle window, every run found
    python scripts/plot_uncertainty.py --window 50 --models gp_variance gp_full

Finds every <model>_predictions.csv under results/metrics/ (subfolders too) that has the
predictive Gaussian (mu and sigma columns), so the GP and the deep ensemble show up side by
side, a row per method. The scores, <model>.csv, must be in the same folder.
Prints the test-split scores and writes PNG + PDF figures to results/figures/:
    uncertainty_w<window>_calibration  observed vs nominal coverage, a line per split
    uncertainty_w<window>_intervals    median and interval per test cell vs observed cycle life
"""

import argparse

import pandas as pd

from battery_ml.config import load_config
from battery_ml.evaluation.plots import plot_calibration, plot_intervals, save_figure, use_style
from battery_ml.features import FEATURE_SETS

SCORE_COLUMNS = ["rmse", "coverage", "width", "interval_score", "nll", "z_mean", "z_sd"]


def find_runs(metrics_dir):
    """{model name: predictions CSV} for every run with mu and sigma, GP first, then by feature set."""
    runs = {}
    for path in sorted(metrics_dir.rglob("*_predictions.csv")):
        if {"mu", "sigma"} <= set(pd.read_csv(path, nrows=0).columns):
            name = path.name.removesuffix("_predictions.csv")
            if name in runs:
                raise SystemExit(f"{name} is in two places: {runs[name]} and {path}")
            runs[name] = path

    def order(name):
        method, _, feature_set = name.rpartition("_")
        rank = FEATURE_SETS.index(feature_set) if feature_set in FEATURE_SETS else len(FEATURE_SETS)
        return (method != "gp", method, rank)

    return {name: runs[name] for name in sorted(runs, key=order)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--window", type=int, default=100, help="early-prediction window to plot")
    parser.add_argument("--models", nargs="+", default=None, help="e.g. gp_variance gp_full (default: all found)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    metrics_dir = cfg["paths"]["results_dir"] / "metrics"
    figures_dir = cfg["paths"]["results_dir"] / "figures"
    runs = find_runs(metrics_dir)
    models = args.models or list(runs)
    if not models:
        raise SystemExit(f"No predictions with mu and sigma in {metrics_dir}; run scripts/run_uncertainty.py first")
    missing = [m for m in models if m not in runs]
    if missing:
        raise SystemExit(f"No predictions with mu and sigma for {missing} under {metrics_dir}")

    scores = pd.concat(pd.read_csv(runs[m].with_name(f"{m}.csv")) for m in models)
    predictions = pd.concat(pd.read_csv(runs[m], index_col="cell_id") for m in models)
    scores = scores[(scores["window"] == args.window) & (scores["split"] != "train")]
    predictions = predictions[predictions["window"] == args.window]
    if predictions.empty:
        raise SystemExit(f"No results for the {args.window}-cycle window in {models}")

    level = cfg["uncertainty"]["interval_level"]
    print(f"Test splits, first {args.window} cycles (RMSE, width, interval score in cycles; "
          f"{level:.0%} interval; NLL in nats; z: bias and spread of standardized residuals)")
    table = scores.set_index(["model", "split"])[SCORE_COLUMNS].reindex(models, level="model")
    print(table.round(2).to_string())

    use_style()
    stem = f"uncertainty_w{args.window}"
    log_target = cfg["features"]["log_target"]
    fig = plot_calibration(predictions, f"Calibration of prediction intervals, first {args.window} cycles", log_target)
    save_figure(fig, figures_dir / f"{stem}_calibration")
    fig = plot_intervals(predictions, f"{level:.0%} prediction intervals on the test cells, first {args.window} cycles")
    save_figure(fig, figures_dir / f"{stem}_intervals")
    print(f"\nSaved {stem}_calibration, {stem}_intervals (.png, .pdf) to {figures_dir}")


if __name__ == "__main__":
    main()
