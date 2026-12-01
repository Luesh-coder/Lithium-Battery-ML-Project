"""Curve-shaped inputs for the deep models (1D CNN, deep ensembles)."""

import numpy as np

from .severson import build_feature_table, delta_q


def delta_q_curves(cells, cell_ids, ref, last):
    """Stack delta Q(V) curves into an array of shape (n_cells, 1, n_voltage_points)."""
    return np.stack([delta_q(cells[cid], ref, last) for cid in cell_ids])[:, None, :]


def network_inputs(cells, cell_ids, ref, last, scalar_features=None):
    """(delta Q curves, Severson features or None, cycle life) for the cells, in that order.

    This is what CNNRegressor and the deep ensemble take; `scalar_features` names a Severson
    feature set [1] for the dense head, or None for curves only.
    """
    curves = delta_q_curves(cells, cell_ids, ref, last)
    y = np.array([cells[cid]["cycle_life"] for cid in cell_ids], dtype=float)
    if scalar_features is None:
        return curves, None, y
    X, _ = build_feature_table(cells, cell_ids, scalar_features, ref, last)
    return curves, X.to_numpy(dtype=float), y
