"""Choosing the reference cycle of an early-prediction window from the training cells.

A window that uses the first `last` cycles builds its features on delta Q(V) =
Q_last(V) - Q_ref(V). [1] uses ref = 10 for last = 100 and gives no rule for shorter
windows. Here every candidate ref in 2..last-1 is scored by repeated K-fold cross-validation
of the one-feature variance model (log10 cycle life linear in log10 var delta Q) on the
training cells. Cycle 1 is never a candidate, because its Q(V) curve is missing in batch 1.

The CV error is measured on the scale the model is fit on (log10 cycle life), the criterion
the elastic net also uses for its own cross-validation. In cycles, the squared errors are
dominated by the longest-lived training cell (b1c1, 2160 cycles): it carries 40-80% of the
total at most refs, so the scan would mostly measure how well that one cell is predicted.

The CV curve is flat over wide ranges of ref, where the lowest point is decided by noise. So
the choice follows the one-standard-error rule [5]: the earliest ref whose CV error is within
one standard error of the lowest. Every ref is scored on the same folds, so the standard error
is that of the paired, per-cell difference from the lowest ref. That standard error assumes no
single cell dominates the difference (if one cell carries all of it, mean and standard error
are equal, so the ref passes however large the difference); on the log scale none does. The
earliest such ref has the largest gap, and so the most fade, between the two curves that CV
can't tell apart from the best ref.

Only training cells enter, so the choice can't leak test data. Picking among many candidates
makes the chosen CV error optimistic, but the test scores stay honest.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from .severson import build_feature_table

FIRST_REFERENCE = 2  # cycle 1's Q(V) curve is all-NaN in batch 1


def reference_candidates(last):
    """Reference cycles that can pair with `last`: 2..last-1."""
    return list(range(FIRST_REFERENCE, last))


def scan_reference(cells, cell_ids, last, refs=None, n_splits=5, n_repeats=20, seed=0, log_target=True,
                   make_model=LinearRegression):
    """Cross-validated error of the variance model for each candidate reference cycle.

    Every candidate is scored on the same folds: n_repeats shuffles of n_splits-fold CV of
    `make_model()` fit to log10 var delta Q_{last - ref} (to log10 cycle life when `log_target`).
    Each cell's held-out squared error on the model's target scale is averaged over the repeats.
    Returns a DataFrame with a row per ref:
        cv_rmse         root of the mean of those squared errors (log10 cycle life when `log_target`)
        excess_mse      how far its mean squared error is above the lowest ref's
        excess_se       standard error of that difference, from the per-cell differences
        cv_rmse_cycles  the same CV predictions scored in cycles, for reference only
        r               correlation of the feature with the target on these cells
    A ref whose feature isn't finite for every cell gets NaN scores, so it can't be chosen.
    """
    refs = reference_candidates(last) if refs is None else list(refs)
    n = len(cell_ids)
    if n < n_splits:
        raise ValueError(f"{n_splits}-fold CV needs at least {n_splits} cells; got {n}")
    folds = [list(KFold(n_splits, shuffle=True, random_state=seed + r).split(cell_ids)) for r in range(n_repeats)]

    rows, squared = [], {}
    for ref in refs:
        X, y = build_feature_table(cells, cell_ids, "variance", ref, last)
        x, y = X.to_numpy(dtype=float), y.to_numpy(dtype=float)
        target = np.log10(y) if log_target else y
        if not np.isfinite(x).all():
            rows.append({"ref": ref, "cv_rmse": np.nan, "cv_rmse_cycles": np.nan, "r": np.nan})
            continue
        predicted = np.empty((n_repeats, n))
        for i, repeat in enumerate(folds):
            for train, test in repeat:
                predicted[i, test] = make_model().fit(x[train], target[train]).predict(x[test])
        squared[ref] = ((predicted - target) ** 2).mean(axis=0)
        in_cycles = 10**predicted if log_target else predicted
        rows.append({"ref": ref, "cv_rmse": np.sqrt(squared[ref].mean()),
                     "cv_rmse_cycles": np.sqrt(((in_cycles - y) ** 2).mean()),
                     "r": np.corrcoef(x[:, 0], target)[0, 1]})

    scan = pd.DataFrame(rows).assign(excess_mse=np.nan, excess_se=np.nan)
    if squared:
        lowest = squared[lowest_reference(scan)]
        for ref, cell_errors in squared.items():
            difference = cell_errors - lowest
            scan.loc[scan["ref"] == ref, ["excess_mse", "excess_se"]] = [
                difference.mean(), difference.std(ddof=1) / np.sqrt(n)
            ]
    return scan[["ref", "cv_rmse", "excess_mse", "excess_se", "cv_rmse_cycles", "r"]]


def constant_cv_rmse(cells, cell_ids, n_splits=5, n_repeats=20, seed=0, log_target=True):
    """CV RMSE of predicting each held-out cell by the training folds' mean target, on the same
    folds and scale as scan_reference: the error of a feature that carries no information."""
    target = np.array([cells[cid]["cycle_life"] for cid in cell_ids], dtype=float)
    target = np.log10(target) if log_target else target
    folds = [KFold(n_splits, shuffle=True, random_state=seed + r).split(cell_ids) for r in range(n_repeats)]
    squared = [(target[test] - target[train].mean()) ** 2 for repeat in folds for train, test in repeat]
    return float(np.sqrt(np.concatenate(squared).mean()))


def lowest_reference(scan):
    """The ref with the lowest CV RMSE in a scan_reference table (the earliest on a tie)."""
    scores = scan.dropna(subset=["cv_rmse"])
    if scores.empty:
        raise ValueError("no candidate reference cycle has a finite CV RMSE")
    return int(scores.loc[scores["cv_rmse"].idxmin(), "ref"])


def within_one_se(scan):
    """Boolean Series: the refs whose CV error is within one standard error of the lowest's [5]."""
    return scan["excess_mse"] <= scan["excess_se"]


def best_reference(scan):
    """The one-standard-error choice [5]: the earliest ref within one SE of the lowest."""
    lowest_reference(scan)  # raises when nothing is usable
    return int(scan.loc[within_one_se(scan), "ref"].min())
