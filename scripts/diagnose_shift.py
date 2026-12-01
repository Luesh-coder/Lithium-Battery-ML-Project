"""Which features shift in batch 3, and which of them bias the GP there?

    python scripts/diagnose_shift.py                         # 100-cycle window, full features
    python scripts/diagnose_shift.py --window 50 --feature-set discharge
    python scripts/diagnose_shift.py --drop-group min_ir qd_cycle2 qd_fade_intercept

1. Feature shift. For each feature and test split: the split's mean minus the training
   mean, in training standard deviations (shift_sd), and the fraction of the split's cells
   outside the training range (frac_outside), where the GP has to extrapolate.
2. GP ablation. The GP from run_uncertainty.py, refit on all features; on all but one, for
   each feature ("without <f>"); without each group in FEATURE_GROUPS and --drop-group
   ("without <f> + <g>"); and on log_var_dq plus one, for each other feature
   ("variance + <f>"), next to "variance only". Every fit is scored like run_uncertainty.py.
   A feature carries the batch-3 bias if dropping it brings the secondary-test z_mean
   toward 0, or adding it to the variance feature pushes z_mean up (z > 0: cells outlive
   the prediction). Features that measure the same thing need dropping together: with
   only one of them gone, the GP uses the other.

Outputs:
    results/metrics/shift_features_<feature set>.csv  window, split, feature, train_mean, train_sd,
                                                       split_mean, shift_sd, frac_outside
    results/metrics/shift_ablation_<feature set>.csv  window, subset, split, <run_uncertainty.py scores>
"""

import argparse

import numpy as np
import pandas as pd

from battery_ml.config import load_config
from battery_ml.data import SPLITS, load_cells, severson_splits
from battery_ml.evaluation import score_gaussian
from battery_ml.features import build_feature_table
from battery_ml.models.gaussian_process import fit_gp, predict_gaussian

VARIANCE_FEATURE = "log_var_dq"
TEST_SPLITS = ("primary_test", "secondary_test")
# Features that measure the same property, also dropped as a group. The capacity fade over
# the first 100 cycles is tiny, so qd_fade_intercept (QD fitted back to cycle 0) is nearly
# qd_cycle2. A group is skipped when the feature set lacks any of its features.
FEATURE_GROUPS = (
    ("qd_cycle2", "qd_fade_intercept"),  # capacity level
    ("min_ir", "ir_last_minus_cycle2"),  # internal resistance
)


def feature_shift(X_train, X_test):
    """Per feature: how far the test cells sit from the training cells."""
    mean, sd = X_train.mean(), X_train.std()
    outside = (X_test < X_train.min()) | (X_test > X_train.max())
    return pd.DataFrame(
        {
            "train_mean": mean,
            "train_sd": sd,
            "split_mean": X_test.mean(),
            "shift_sd": (X_test.mean() - mean) / sd,
            "frac_outside": outside.mean(),
        }
    ).rename_axis("feature")


def feature_subsets(features, groups=FEATURE_GROUPS):
    """(label, columns) for the ablation: all, leave one out, leave a group out, variance plus one."""
    features = list(features)
    yield "all", features
    for f in features:
        yield f"without {f}", [c for c in features if c != f]
    for group in groups:
        if set(group) <= set(features):
            yield "without " + " + ".join(group), [c for c in features if c not in group]
    yield "variance only", [VARIANCE_FEATURE]
    for f in features:
        if f != VARIANCE_FEATURE:
            yield f"variance + {f}", [VARIANCE_FEATURE, f]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--window", type=int, default=100, help="early-prediction window")
    parser.add_argument("--feature-set", choices=("discharge", "full"), default="full")
    parser.add_argument(
        "--drop-group",
        nargs="+",
        action="append",
        default=[],
        metavar="FEATURE",
        help="also refit without these features together (repeatable); adds to FEATURE_GROUPS",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ref, last = cfg["windows"][args.window]["ref"], cfg["windows"][args.window]["last"]
    level, log_target = cfg["uncertainty"]["interval_level"], cfg["features"]["log_target"]

    cells = load_cells(cfg["paths"]["preprocessed_dir"] / cfg["data"]["output_file"])
    splits = severson_splits(cells)
    data = {split: build_feature_table(cells, splits[split], args.feature_set, ref, last) for split in SPLITS}
    X_train, y_train = data["train"]
    target = np.log10(y_train) if log_target else y_train
    unknown = {f for group in args.drop_group for f in group} - set(X_train.columns)
    if unknown:
        parser.error(f"--drop-group: {sorted(unknown)} not in the {args.feature_set} features {list(X_train.columns)}")
    groups = [*FEATURE_GROUPS, *map(tuple, args.drop_group)]

    shift = pd.concat(
        feature_shift(X_train, data[split][0]).assign(window=args.window, split=split).reset_index()
        for split in TEST_SPLITS
    )
    shift = shift[["window", "split", "feature", "train_mean", "train_sd", "split_mean", "shift_sd", "frac_outside"]]

    rows, order = [], []
    for subset, columns in feature_subsets(X_train.columns, groups):
        order.append(subset)
        model = fit_gp(X_train[columns], target, cfg["gaussian_process"], cfg["seed"])
        for split, (X, y) in data.items():
            mu, sigma = predict_gaussian(model, X[columns])
            scores = score_gaussian(y, mu, sigma, level, log_target)
            rows.append({"window": args.window, "subset": subset, "split": split, **scores})
    ablation = pd.DataFrame(rows)

    out_dir = cfg["paths"]["results_dir"] / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    shift.to_csv(out_dir / f"shift_features_{args.feature_set}.csv", index=False)
    ablation.to_csv(out_dir / f"shift_ablation_{args.feature_set}.csv", index=False)

    print(f"Feature shift vs train, {args.feature_set} features, first {args.window} cycles")
    print("(shift_sd: split mean - train mean, in train SDs; frac_outside: share of cells outside the train range)")
    table = shift.pivot(index="feature", columns="split", values=["shift_sd", "frac_outside"])
    print(table.reindex(X_train.columns).round(2).to_string())

    print(f"\nGP ablation (z_mean > 0: cells outlive the prediction; {level:.0%} interval; NLL in nats)")
    columns = {"primary_test": ["rmse", "z_mean", "nll"], "secondary_test": ["rmse", "coverage", "z_mean", "z_sd", "nll"]}
    table = pd.concat(
        {split: ablation[ablation.split == split].set_index("subset")[cols] for split, cols in columns.items()}, axis=1
    )
    print(table.reindex(order).round(2).to_string())


if __name__ == "__main__":
    main()
