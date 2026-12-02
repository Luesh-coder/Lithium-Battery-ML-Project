"""Choose the reference cycle of each early-prediction window from the training cells only.

    python scripts/choose_reference.py                    # every window in the config
    python scripts/choose_reference.py --windows 50 20 10

For a window that uses the first `last` cycles, every reference cycle ref in 2..last-1 gives
a variance feature, log10 var(Q_last(V) - Q_ref(V)) [1]. Each candidate is scored by
repeated K-fold cross-validation of the one-feature linear model on the training cells
(battery_ml.features.scan_reference), with the error measured in log10 cycle life, the scale
the model is fit on. Every ref is scored on the same folds, so each one's excess over the
lowest CV error has a standard error from the paired, per-cell differences. The choice follows
the one-standard-error rule [5]: the earliest ref within one standard error of the lowest,
since the CV curve is flat over wide ranges where the lowest point is noise. Test cells are
never loaded into the scan, so the choice can't leak test data.

The script doesn't edit the config. It prints each window's chosen ref next to the one in
`windows:` in the config; copy the refs you accept there. The 100-cycle window keeps ref 10
from [1], so its results stay comparable with [1]'s Table 1; its scan checks the method.
Outputs:
    results/metrics/reference_scan.csv   window, last, ref, cv_rmse, excess_mse, excess_se,
                                         cv_rmse_cycles, r
    results/figures/reference_scan.{png,pdf}
"""

import argparse

import pandas as pd

from battery_ml.config import load_config
from battery_ml.data import load_cells, severson_splits
from battery_ml.evaluation.plots import plot_reference_scan, save_figure, use_style
from battery_ml.features import best_reference, constant_cv_rmse, lowest_reference, scan_reference, within_one_se


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--windows", type=int, nargs="+", default=None, help="e.g. 50 20 10 (default: all)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    windows = args.windows or list(cfg["windows"])
    s = cfg["reference_selection"]
    log_target = cfg["features"]["log_target"]
    cv = {"n_splits": s["n_splits"], "n_repeats": s["n_repeats"], "seed": cfg["seed"], "log_target": log_target}
    cells = load_cells(cfg["paths"]["preprocessed_dir"] / cfg["data"]["output_file"])
    train = severson_splits(cells)["train"]  # the only cells the scan sees

    scans, rows = [], []
    for window in windows:
        last, configured = cfg["windows"][window]["last"], cfg["windows"][window]["ref"]
        scan = scan_reference(cells, train, last, **cv)
        scans.append(scan.assign(window=window, last=last))
        lowest, chosen = lowest_reference(scan), best_reference(scan)
        at = scan.assign(within=within_one_se(scan)).set_index("ref")
        known = configured in at.index
        rows.append({
            "window": window, "last": last,
            "lowest_ref": lowest, "lowest_cv_rmse": at.loc[lowest, "cv_rmse"],
            "n_within_1se": int(at["within"].sum()),
            "chosen_ref": chosen, "chosen_cv_rmse": at.loc[chosen, "cv_rmse"],
            "chosen_cycles": at.loc[chosen, "cv_rmse_cycles"], "chosen_r": at.loc[chosen, "r"],
            "config_ref": configured,
            "config_cv_rmse": at.loc[configured, "cv_rmse"] if known else float("nan"),
            "config_within_1se": bool(at.loc[configured, "within"]) if known else False,
        })
    scan = pd.concat(scans)[["window", "last", "ref", "cv_rmse", "excess_mse", "excess_se", "cv_rmse_cycles", "r"]]
    summary = pd.DataFrame(rows).set_index("window")
    constant = constant_cv_rmse(cells, train, **cv)

    metrics_dir = cfg["paths"]["results_dir"] / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    scan.to_csv(metrics_dir / "reference_scan.csv", index=False)

    unit = "log10 cycle life" if log_target else "cycles"
    print(f"Reference cycle scan on the {len(train)} training cells ({s['n_splits']}-fold CV x {s['n_repeats']} "
          f"repeats of the variance model; CV RMSE in {unit}).\n"
          f"n_within_1se: refs whose CV error is within one paired standard error of the lowest; "
          f"chosen: the earliest of them [5];\nchosen_cycles: its CV RMSE in cycles; "
          f"chosen_r: correlation of its feature with the target.\n"
          f"Predicting the mean (no feature) scores {constant:.4f}.")
    print(summary.round({"lowest_cv_rmse": 4, "chosen_cv_rmse": 4, "chosen_cycles": 1, "chosen_r": 3,
                         "config_cv_rmse": 4}).to_string())
    print("\nChosen reference per window, for `windows:` in the config:")
    for window, row in summary.iterrows():
        print(f"  {window}: {{ref: {row['chosen_ref']}, last: {row['last']}}}")

    use_style()
    configured = {w: cfg["windows"][w]["ref"] for w in windows}
    fig = plot_reference_scan(scan, configured, "Choosing the reference cycle: cross-validation on the training cells",
                              ylabel=f"CV RMSE ({unit})", constant=constant)
    figures_dir = cfg["paths"]["results_dir"] / "figures"
    save_figure(fig, figures_dir / "reference_scan")
    print(f"\nSaved reference_scan.csv to {metrics_dir} and reference_scan (.png, .pdf) to {figures_dir}")


if __name__ == "__main__":
    main()
