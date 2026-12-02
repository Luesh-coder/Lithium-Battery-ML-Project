import numpy as np
import pandas as pd
import pytest

from battery_ml.data.loader import N_VOLTAGE_POINTS
from battery_ml.features import (
    best_reference,
    constant_cv_rmse,
    lowest_reference,
    reference_candidates,
    scan_reference,
    within_one_se,
)
from conftest import make_cell


def planted_cells(planted=6, last=20, n=30):
    """Cells whose cycle life is set exactly by var(Q_last - Q_planted). Every other cycle's curve
    carries noise of a random, life-unrelated size, so any other reference blurs the feature.
    Cycle 1's curve is all-NaN, as in batch 1."""
    rng = np.random.default_rng(0)
    v = np.linspace(0, 1, N_VOLTAGE_POINTS)
    shape = np.sin(2 * np.pi * v)
    cells = {}
    for i, life in enumerate(np.geomspace(400, 2000, n)):
        cell = make_cell(i, cycle_life=float(life))
        n_cycles = len(cell["Qdlin"])
        noise_sd = rng.uniform(0.003, 0.03, (n_cycles, 1))
        q = 1.1 * v + noise_sd * rng.standard_normal((n_cycles, N_VOLTAGE_POINTS))
        q[planted - 1] = 1.1 * v
        q[last - 1] = 1.1 * v + 10 / life * shape
        q[0] = np.nan
        cell["Qdlin"] = q.astype(np.float32)
        cells[f"b1c{i}"] = cell
    return cells


def test_candidates_start_after_cycle_1():
    assert reference_candidates(10) == [2, 3, 4, 5, 6, 7, 8, 9]


def test_scan_scores_every_candidate(cells):
    scan = scan_reference(cells, list(cells), last=20, n_splits=4, n_repeats=3, seed=1)
    assert list(scan.columns) == ["ref", "cv_rmse", "excess_mse", "excess_se", "cv_rmse_cycles", "r"]
    assert scan["ref"].tolist() == list(range(2, 20))
    assert np.isfinite(scan.to_numpy()).all()
    lowest = scan.set_index("ref").loc[lowest_reference(scan)]
    assert lowest["excess_mse"] == 0 and lowest["excess_se"] == 0  # paired with itself
    assert (scan["excess_mse"] >= 0).all()
    again = scan_reference(cells, list(cells), last=20, n_splits=4, n_repeats=3, seed=1)
    pd.testing.assert_frame_equal(scan, again)  # same seed, same folds


def test_scan_finds_the_planted_reference():
    cells = planted_cells(planted=6, last=20)
    scan = scan_reference(cells, list(cells), last=20, n_repeats=5)
    assert best_reference(scan) == 6
    best = scan.set_index("ref").loc[6]
    assert best["cv_rmse_cycles"] < 1 and best["r"] == pytest.approx(-1, abs=1e-4)  # exact, up to float32
    assert (scan.set_index("ref").drop(6)["cv_rmse_cycles"] > 20).all()


def test_scan_scores_on_the_model_scale():
    cells = planted_cells(planted=6, last=20)
    log = scan_reference(cells, list(cells), last=20, refs=[6, 9], n_repeats=2).set_index("ref")
    assert (log["cv_rmse"] < 1).all() and log.loc[9, "cv_rmse_cycles"] > 20  # log10 cycle life vs cycles
    raw = scan_reference(cells, list(cells), last=20, refs=[6, 9], n_repeats=2, log_target=False)
    pd.testing.assert_series_equal(raw["cv_rmse"], raw["cv_rmse_cycles"], check_names=False)


def test_constant_baseline():
    cells = planted_cells(planted=6, last=20)
    ids = list(cells)
    constant = constant_cv_rmse(cells, ids, n_repeats=5)
    life = np.log10([cells[c]["cycle_life"] for c in ids])
    assert constant == pytest.approx(life.std() * np.sqrt(1 + 1 / 24), rel=0.15)  # 24 training cells per fold
    scan = scan_reference(cells, ids, last=20, refs=[6], n_repeats=5)
    assert scan["cv_rmse"].iloc[0] < constant


def test_unusable_reference_is_never_chosen():
    cells = planted_cells(planted=6, last=20)
    scan = scan_reference(cells, list(cells), last=20, refs=[1, 6, 9], n_repeats=2)  # cycle 1 is NaN
    assert scan.set_index("ref").loc[1].isna().all()
    assert best_reference(scan) == 6
    with pytest.raises(ValueError, match="finite"):
        best_reference(scan[scan["ref"] == 1])


def test_one_standard_error_rule():
    scan = pd.DataFrame({"ref": [2, 3, 4, 5, 6, 7], "cv_rmse": [200.0, 104.0, 108.0, 100.0, 103.0, 100.0],
                         "excess_mse": [2e4, 900.0, 1700.0, 0.0, 700.0, 0.0],
                         "excess_se": [3e3, 1000.0, 1000.0, 0.0, 600.0, 0.0]})
    assert lowest_reference(scan) == 5  # the earliest of the two lowest
    assert within_one_se(scan).tolist() == [False, True, False, True, False, True]
    assert best_reference(scan) == 3  # earliest within one SE; ref 6 is closer in RMSE but its SE is smaller
    assert best_reference(scan.assign(excess_se=0.0)) == 5


def test_scan_needs_enough_cells(cells):
    with pytest.raises(ValueError, match="at least 5 cells"):
        scan_reference(cells, list(cells)[:3], last=10)
