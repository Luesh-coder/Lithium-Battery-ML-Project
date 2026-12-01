"""Step 4 (Weeks 5-6): prediction intervals from a Gaussian process and deep ensembles.

    python scripts/run_uncertainty.py                                # GP, every window and feature set
    python scripts/run_uncertainty.py --windows 100 --feature-sets variance full
    python scripts/run_uncertainty.py --windows 100 --methods deep_ensemble
    python scripts/run_uncertainty.py --windows 100 --methods deep_ensemble --feature-sets none

Each method is fit on the train split only and predicts a Gaussian N(mu, sigma**2) over
log10 cycle life for every cell. battery_ml.evaluation.score_gaussian scores it on all
three splits: RMSE and MAPE of the median; coverage, mean width (cycles) and interval score
of the central interval at uncertainty.interval_level; NLL; and the mean and SD of the
standardized residuals z (bias and calibration of the spread).

- gp: a Gaussian process on a Severson feature set [1] (gaussian_process: in the config).
- deep_ensemble: uncertainty.ensemble_size CNNs on the delta Q(V) curves [3], each also
  given the Severson feature set in its dense head ("none": curves only). Architecture and
  training come from cnn: in the config, with deep_ensemble.training on top (the Gaussian
  NLL loss). With deep_ensemble.refit, the members' early stopping only picks the epoch
  count (the median of their best epochs), and each member is then retrained on all the
  training cells for that many epochs. The whole ensemble is trained deep_ensemble.repeats
  times with different seeds (--repeats), to measure how much its scores move from run to
  run; the GP has no such randomness. Trains on the GPU when there is one.

The feature sets default to gaussian_process.feature_sets and deep_ensemble.feature_sets;
--feature-sets sets both.

Outputs, with <name> = gp_<feature set> or deep_ensemble_<feature set or "curves">:
    results/metrics/<name>.csv              window, model, split, rmse, mape, coverage, width,
                                            interval_score, nll, z_mean, z_sd
    results/metrics/<name>_predictions.csv  per cell: median and interval in cycles, mu and sigma
                                            (deep ensemble: also sigma_aleatoric, sigma_epistemic)
    results/metrics/<name>_kernel.csv       GP: fitted hyperparameters per window
    results/metrics/<name>_members.csv      deep ensemble: each member scored on its own (and its epochs)
    results/metrics/<name>_repeats.csv      deep ensemble: every repeat's scores, refit epochs and mean SDs
                                            (repeat 0 is the one in the other files)
    results/metrics/<name>_history.csv      deep ensemble: train / validation NLL per stage, member and epoch
                                            (stage "validation": the early-stopped round; "refit": the
                                            members kept, trained on every training cell)
    results/models/<name>_w<window>.pt      deep ensemble: list of member checkpoints. Reload with
        DeepEnsemble.from_members([CNNRegressor.from_checkpoint(c) for c in torch.load(path, weights_only=True)])

Plot them with scripts/plot_uncertainty.py.
"""

import argparse
import time

import numpy as np
import pandas as pd

from battery_ml.config import load_config
from battery_ml.data import SPLITS, load_cells, severson_splits
from battery_ml.evaluation import gaussian_interval, score_gaussian
from battery_ml.features import FEATURE_SETS, build_feature_table, network_inputs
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
    predictions = pd.concat(predictions).rename_axis("cell_id")
    return name, pd.DataFrame(scores), predictions, {"kernel": pd.DataFrame(kernels)}


def run_deep_ensemble(cfg, cells, splits, feature_set, windows):
    """Train and score deep ensembles of CNNs on delta Q curves (plus a Severson feature set) per window.

    The ensemble is trained deep_ensemble.repeats times; repeat r uses member seeds
    seed + r * ensemble_size + m. Repeat 0 (the configured seed) gives the scores,
    predictions, members, history and checkpoint; every repeat is scored in <name>_repeats.csv.
    """
    import torch  # only the deep ensemble needs PyTorch

    from battery_ml.models.cnn import CNNRegressor
    from battery_ml.models.deep_ensemble import DeepEnsemble, gaussian_mixture

    scalar_features = None if feature_set == "none" else feature_set
    name = f"deep_ensemble_{scalar_features or 'curves'}"
    level = cfg["uncertainty"]["interval_level"]
    log_target = cfg["features"]["log_target"]
    size, repeats = cfg["uncertainty"]["ensemble_size"], cfg["deep_ensemble"]["repeats"]
    architecture = cfg["cnn"]["architecture"]
    training = {**cfg["cnn"]["training"], **cfg["deep_ensemble"]["training"]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = cfg["paths"]["results_dir"] / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    def make_member(seed, epochs=None):
        """An early-stopped member, or for the refit one trained on every cell for `epochs` epochs."""
        config = training if epochs is None else {**training, "epochs": epochs, "val_fraction": 0}
        return CNNRegressor(architecture, config, seed, device)

    scores, predictions, members, histories, repeat_scores = [], [], [], [], []
    for window in windows:
        ref, last = cfg["windows"][window]["ref"], cfg["windows"][window]["last"]
        data = {split: network_inputs(cells, splits[split], ref, last, scalar_features) for split in SPLITS}
        curves, scalars, y_train = data["train"]
        target = np.log10(y_train) if log_target else y_train

        for repeat in range(repeats):
            base_seed = cfg["seed"] + repeat * size
            started = time.perf_counter()
            ensemble = DeepEnsemble(make_member, size, base_seed, refit=cfg["deep_ensemble"]["refit"])
            ensemble.fit(curves, target, scalars)
            elapsed = time.perf_counter() - started
            epochs = f", refit for {ensemble.epochs} epochs" if ensemble.refit else ""
            print(f"{name}, window {window}, repeat {repeat} (seeds {base_seed}-{base_seed + size - 1}, {device}): "
                  f"trained in {elapsed:.0f} s{epochs}")
            if repeat == 0:
                torch.save([m.checkpoint() for m in ensemble.members], model_dir / f"{name}_w{window}.pt")
                histories.append(ensemble_history(ensemble, window))

            for split, (curves_s, scalars_s, y) in data.items():
                y = pd.Series(y, index=pd.Index(splits[split], name="cell_id"))
                mus, sigmas = ensemble.predict_members(curves_s, scalars_s)
                mu, sigma, aleatoric, epistemic = gaussian_mixture(mus, sigmas)
                split_scores = score_gaussian(y, mu, sigma, level, log_target)
                repeat_scores.append(
                    {"window": window, "repeat": repeat, "base_seed": base_seed, "epochs": ensemble.epochs,
                     "split": split, **split_scores, "sigma": sigma.mean(),
                     "sigma_aleatoric": aleatoric.mean(), "sigma_epistemic": epistemic.mean()}
                )
                if repeat > 0:
                    continue
                scores.append({"window": window, "model": name, "split": split, **split_scores})
                predictions.append(
                    gaussian_predictions(window, name, split, y, mu, sigma, level, log_target).assign(
                        sigma_aleatoric=aleatoric, sigma_epistemic=epistemic
                    )
                )
                for m in range(len(mus)):
                    members.append(
                        {"window": window, "member": m, "epochs": ensemble.members[m].best_epoch, "split": split,
                         **score_gaussian(y, mus[m], sigmas[m], level, log_target)}
                    )
    predictions = pd.concat(predictions).rename_axis("cell_id")
    extra = {
        "members": pd.DataFrame(members),
        "history": pd.concat(histories),
        "repeats": pd.DataFrame(repeat_scores),
    }
    return name, pd.DataFrame(scores), predictions, extra


def ensemble_history(ensemble, window):
    """Loss per epoch of every member: the early-stopped round ("validation") and, with refit,
    the members kept ("refit"). Also prints each first-round member's best epoch."""
    stages = {"validation": ensemble.selection_members or ensemble.members}
    if ensemble.refit:
        stages["refit"] = ensemble.members
    for m, member in enumerate(stages["validation"]):
        best = member.history[member.best_epoch - 1]
        print(f"  member {m} (seed {member.seed}): best epoch {member.best_epoch}/{len(member.history)}, "
              f"train NLL {best['train_loss']:.2f}, val NLL {best['val_loss']:.2f} "
              f"on {len(member.val_index)} held-out cells")
    if ensemble.refit:
        final = ", ".join(f"{member.history[-1]['train_loss']:.2f}" for member in ensemble.members)
        print(f"  refit: each member retrained on all training cells for {ensemble.epochs} epochs "
              f"(the median best epoch); final train NLL {final}")
    frames = [
        pd.DataFrame(member.history).assign(window=window, stage=stage, member=m)
        for stage, stage_members in stages.items()
        for m, member in enumerate(stage_members)
    ]
    return pd.concat(frames)[["window", "stage", "member", "epoch", "train_loss", "val_loss"]]


def print_summary(name, scores, predictions, extra, level):
    table = scores.set_index(["window", "split"])[SCORE_COLUMNS].sort_index(ascending=[False, True])
    print(f"\n{name}  (RMSE, width and interval score in cycles; {level:.0%} interval; NLL in nats)")
    print(table.round(2).to_string())
    if "kernel" in extra:
        print(f"fitted kernel:\n{extra['kernel'].set_index('window').T.to_string(float_format='{:.3g}'.format)}")
    if "members" in extra:
        sd = predictions.groupby(["window", "split"])[["sigma", "sigma_aleatoric", "sigma_epistemic"]].mean()
        print("mean predicted SD in log10 cycles (sigma**2 = aleatoric**2 + epistemic**2):")
        print(sd.sort_index(ascending=[False, True]).round(4).to_string())
        single = extra["members"].groupby(["window", "split"])[["rmse", "interval_score", "nll"]].mean()
        print("single members, averaged (compare with the ensemble above):")
        print(single.sort_index(ascending=[False, True]).round(2).to_string())
    repeats = extra.get("repeats")
    if repeats is not None and repeats["repeat"].nunique() > 1:
        columns = ["rmse", "coverage", "interval_score", "nll", "z_mean", "z_sd", "sigma_epistemic"]
        stats = repeats.groupby(["window", "split"])[columns].agg(["mean", "std"])
        spread = pd.DataFrame(
            {c: [f"{m:.3g} ± {sd:.2g}" for m, sd in zip(stats[c]["mean"], stats[c]["std"])] for c in columns},
            index=stats.index,
        )
        print(f"over {repeats['repeat'].nunique()} repeats with different seeds (mean ± SD):")
        print(spread.sort_index(ascending=[False, True]).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--windows", type=int, nargs="+", default=None, help="e.g. 100 50 20 10")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=["gp"])
    parser.add_argument(
        "--feature-sets",
        choices=[*FEATURE_SETS, "none"],
        nargs="+",
        default=None,
        help="Severson feature sets (default: <method>.feature_sets in the config); "
        "'none' = deep ensemble on the curves only",
    )
    parser.add_argument(
        "--repeats", type=int, default=None, help="deep ensemble trainings with different seeds (default: config)"
    )
    args = parser.parse_args()
    if "gp" in args.methods and args.feature_sets and "none" in args.feature_sets:
        parser.error("the GP needs a feature set; 'none' only applies to --methods deep_ensemble")

    cfg = load_config(args.config)
    if args.repeats is not None:
        if args.repeats < 1:
            parser.error("--repeats must be at least 1")
        cfg["deep_ensemble"]["repeats"] = args.repeats
    windows = args.windows or list(cfg["windows"])
    level = cfg["uncertainty"]["interval_level"]
    runners = {"gp": run_gp, "deep_ensemble": run_deep_ensemble}
    config_keys = {"gp": "gaussian_process", "deep_ensemble": "deep_ensemble"}

    cells = load_cells(cfg["paths"]["preprocessed_dir"] / cfg["data"]["output_file"])
    splits = severson_splits(cells)
    out_dir = cfg["paths"]["results_dir"] / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    for method in args.methods:
        for feature_set in args.feature_sets or cfg[config_keys[method]]["feature_sets"]:
            name, scores, predictions, extra = runners[method](cfg, cells, splits, feature_set, windows)
            scores.to_csv(out_dir / f"{name}.csv", index=False)
            predictions.to_csv(out_dir / f"{name}_predictions.csv")
            for suffix, table in extra.items():
                table.to_csv(out_dir / f"{name}_{suffix}.csv", index=False)
            print_summary(name, scores, predictions, extra, level)


if __name__ == "__main__":
    main()
