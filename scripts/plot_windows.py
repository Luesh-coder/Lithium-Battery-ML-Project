"""Early-prediction study: scores against the number of cycles used, for every window run.

    python scripts/plot_windows.py

Reads from results/metrics/: the elastic net in baselines_<fs>.csv, the GP in gp_<fs>.csv,
and the deep ensemble in deep_ensemble_<fs>_repeats.csv (mean and SD over its repeats;
deep_ensemble_<fs>.csv when there is no repeats file). Prints the test scores per window and
writes PNG + PDF figures to results/figures/, with a row per method, a column per feature set
and a line per split:
    windows_rmse            RMSE of the median prediction in cycles (elastic net, GP, ensemble)
    windows_interval_score  interval score of the prediction interval in cycles (GP, ensemble)
    windows_coverage        coverage of the prediction interval, against the nominal level
    windows_nll             negative log-likelihood in nats (GP, ensemble)
"""

import argparse

import pandas as pd

from battery_ml.config import load_config
from battery_ml.evaluation.plots import plot_scores_by_window, save_figure, use_style
from battery_ml.features import FEATURE_SETS

METHODS = ("elastic_net", "gp", "deep_ensemble")
METRICS = {  # metric -> (axis label, methods that have it)
    "rmse": ("RMSE (cycles)", METHODS),
    "interval_score": ("Interval score (cycles)", ("gp", "deep_ensemble")),
    "coverage": ("Coverage", ("gp", "deep_ensemble")),
    "nll": ("NLL (nats)", ("gp", "deep_ensemble")),
}


def load_runs(metrics_dir, feature_sets):
    """Every score row of the three methods: method, feature_set, window, split, repeat, metrics."""
    frames = []
    for fs in feature_sets:
        sources = {
            "elastic_net": metrics_dir / f"baselines_{fs}.csv",
            "gp": metrics_dir / f"gp_{fs}.csv",
            "deep_ensemble": metrics_dir / f"deep_ensemble_{fs}_repeats.csv",
        }
        if not sources["deep_ensemble"].exists():
            sources["deep_ensemble"] = metrics_dir / f"deep_ensemble_{fs}.csv"
        for method, path in sources.items():
            if not path.exists():
                print(f"(no {path.name}; skipping {method} on {fs})")
                continue
            d = pd.read_csv(path)
            if method == "elastic_net":
                d = d[d["model"] == "elastic_net"]
            if "repeat" not in d:
                d = d.assign(repeat=0)
            frames.append(d.assign(method=method, feature_set=fs))
    if not frames:
        raise SystemExit(f"No baseline, GP or deep ensemble scores in {metrics_dir}")
    return pd.concat(frames, ignore_index=True)


def summarize(runs, metric, methods):
    """Mean and SD over repeats of one metric: method, feature_set, window, split, value, sd, runs."""
    d = runs[runs["method"].isin(methods)].dropna(subset=[metric])
    keys = ["method", "feature_set", "window", "split"]
    out = d.groupby(keys, sort=False)[metric].agg(value="mean", sd="std", runs="count").reset_index()
    out.loc[out["runs"] < 2, "sd"] = float("nan")
    return out


def table(summary):
    """Test splits as rows, windows as columns (most cycles first); 'mean ± SD' when repeated."""
    test = summary[summary["split"] != "train"].copy()
    test["shown"] = [
        f"{v:.3g} ± {sd:.2g}" if pd.notna(sd) else f"{v:.3g}" for v, sd in zip(test["value"], test["sd"])
    ]
    wide = test.pivot(index=["method", "feature_set", "split"], columns="window", values="shown")
    return wide[sorted(wide.columns, reverse=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--feature-sets", choices=FEATURE_SETS, nargs="+", default=list(FEATURE_SETS))
    args = parser.parse_args()

    cfg = load_config(args.config)
    metrics_dir = cfg["paths"]["results_dir"] / "metrics"
    figures_dir = cfg["paths"]["results_dir"] / "figures"
    level = cfg["uncertainty"]["interval_level"]
    runs = load_runs(metrics_dir, args.feature_sets)
    windows = sorted(set(runs["window"]), reverse=True)
    repeats = runs.loc[runs["method"] == "deep_ensemble", "repeat"].nunique()
    if len(windows) < 2:
        print(f"Only the {windows[0]}-cycle window has results; run the training scripts for more windows.")

    use_style()
    sd_label = f"SD over the ensemble's {repeats} runs" if repeats > 1 else None
    for metric, (ylabel, methods) in METRICS.items():
        summary = summarize(runs, metric, methods)
        if summary.empty:
            continue
        print(f"\n{metric} on the test splits, by number of cycles used"
              + (f" (ensemble: mean ± SD over {repeats} runs)" if repeats > 1 else ""))
        print(table(summary).to_string())
        coverage = metric == "coverage"
        title = f"{ylabel.split(' (')[0]} by number of cycles used" + (f", {level:.0%} interval" if coverage else "")
        fig = plot_scores_by_window(summary, title, ylabel, reference=level if coverage else None,
                                    percent=coverage, sd_label=sd_label)
        save_figure(fig, figures_dir / f"windows_{metric}")
    print(f"\nSaved windows_{{{','.join(METRICS)}}} (.png, .pdf) to {figures_dir}")


if __name__ == "__main__":
    main()
