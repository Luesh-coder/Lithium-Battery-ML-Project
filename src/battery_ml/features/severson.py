"""Hand-crafted features from Severson et al. (2019), generalized to any cycle window.

All three feature sets are built on delta Q(V) = Q_last(V) - Q_ref(V), the difference
between two discharge capacity curves on the shared voltage grid. With ref=10, last=100
this is the paper's delta Q_{100-10}(V). Summary-based features use cycles 2..last.

One deviation from [1]: single-cycle logging glitches in the summary discharge capacity QD
are replaced (clean_qd) before any QD feature is computed. Two primary-test cells log one
impossible value each (b1c0: 1.54 Ah at cycle 12; b1c18: 2.88 Ah at cycle 40; cells hold
about 1.07 Ah). Left in, each sets qd_max_minus_cycle2 on its own and tilts the fade fit.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

FEATURE_SETS = ("variance", "discharge", "full")

# A cycle whose QD is more than QD_GLITCH_TOLERANCE (relative) away from the median of its
# neighbors (QD_GLITCH_WINDOW cycles centered on it, itself excluded) is a logging glitch.
# Real capacity moves well under 1% per cycle in the first 100 cycles, so a smooth fade, even a
# fast one (b2c1), stays within a fraction of a percent of that median and is left alone.
QD_GLITCH_WINDOW = 5
QD_GLITCH_TOLERANCE = 0.05


def delta_q(cell, ref, last):
    """delta Q(V) between cycles `last` and `ref` (cycles start at 1; curve row k holds cycle k + 1)."""
    q = cell["Qdlin"]
    if ref < 1 or last > len(q):
        raise ValueError(f"cycles must be in 1..{len(q)} (the curves that were kept); got {ref} and {last}")
    return q[last - 1].astype(float) - q[ref - 1].astype(float)


def clean_qd(qd, window=QD_GLITCH_WINDOW, tolerance=QD_GLITCH_TOLERANCE):
    """(cleaned QD, glitch mask): each glitch is replaced by the median of its neighbors.

    The neighbors are the `window` cycles centered on it, itself excluded, so a glitch can't
    pull its own reference. The series is mirrored at both ends, so a glitch on the first or
    last cycle is caught too. Series shorter than `window` are returned unchanged.
    """
    qd = np.asarray(qd, dtype=float)
    if qd.size < window:
        return qd.copy(), np.zeros(qd.shape, dtype=bool)
    half = window // 2
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(qd, half, mode="reflect"), window)
    neighbors = np.delete(windows, half, axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
        median = np.nanmedian(neighbors, axis=1)
    with np.errstate(invalid="ignore"):
        glitch = np.abs(qd - median) > tolerance * np.abs(median)
    return np.where(glitch, median, qd), glitch


def _qd_window(cell, last):
    """Cycles 2..last and their raw QD: the cycles every QD feature uses, and the only ones
    clean_qd sees. Cycle 1 is left out because batch 1 logs it as 0 Ah (its curve row is NaN),
    which would otherwise sit in the neighbor median of cycles 2 and 3. Cycles after `last`
    are left out so nothing from after the window leaks into the features."""
    s = cell["summary"]
    keep = (s["cycle"] >= 2) & (s["cycle"] <= last)
    return s["cycle"][keep], s["QD"][keep]


def qd_glitches(cells, last, cell_ids=None):
    """Every QD value clean_qd replaces in cycles 2..last: cell_id, cycle, qd, replaced_with."""
    rows = []
    for cid in cell_ids if cell_ids is not None else cells:
        cycles, raw = _qd_window(cells[cid], last)
        cleaned, glitch = clean_qd(raw)
        for cycle, qd, new in zip(cycles[glitch], raw[glitch], cleaned[glitch]):
            rows.append({"cell_id": cid, "cycle": int(cycle), "qd": float(qd), "replaced_with": float(new)})
    return pd.DataFrame(rows, columns=["cell_id", "cycle", "qd", "replaced_with"])


def _summary_window(cell, key, first, last):
    """Summary values for cycles first..last (inclusive), looked up by cycle number."""
    s = cell["summary"]
    mask = (s["cycle"] >= first) & (s["cycle"] <= last)
    return s["cycle"][mask], s[key][mask]


def _summary_at(cell, key, cycle):
    _, values = _summary_window(cell, key, cycle, cycle)
    if values.size == 0:
        raise ValueError(f"no summary value for {key} at cycle {cycle}")
    return values[0]


def _log_abs(x):
    return np.log10(np.abs(x))


def cell_features(cell, feature_set, ref, last):
    """Feature dict for one cell."""
    dq = delta_q(cell, ref, last)
    feats = {"log_var_dq": _log_abs(np.var(dq))}
    if feature_set == "variance":
        return feats

    qd_cycles, qd = _qd_window(cell, last)
    qd = clean_qd(qd)[0]
    if not np.any(qd_cycles == 2):
        raise ValueError("no summary value for QD at cycle 2")
    qd2 = qd[qd_cycles == 2][0]
    feats["log_min_dq"] = _log_abs(np.min(dq))
    feats["qd_cycle2"] = qd2

    if feature_set == "discharge":
        feats["log_skew_dq"] = _log_abs(skew(dq))
        feats["log_kurt_dq"] = _log_abs(kurtosis(dq))
        feats["qd_max_minus_cycle2"] = np.max(qd) - qd2
        return feats

    if feature_set == "full":
        slope, intercept = np.polyfit(qd_cycles, qd, 1)
        _, charge_time = _summary_window(cell, "chargetime", 2, 6)
        t_cycles, t_avg = _summary_window(cell, "Tavg", 2, last)
        _, ir = _summary_window(cell, "IR", 2, last)
        feats["qd_fade_slope"] = slope
        feats["qd_fade_intercept"] = intercept
        feats["mean_charge_time_first5"] = np.mean(charge_time)
        feats["temperature_integral"] = np.trapezoid(t_avg, t_cycles)
        feats["min_ir"] = np.min(ir[ir > 0])
        feats["ir_last_minus_cycle2"] = _summary_at(cell, "IR", last) - _summary_at(cell, "IR", 2)
        return feats

    raise ValueError(f"unknown feature set {feature_set!r}; expected one of {FEATURE_SETS}")


def build_feature_table(cells, cell_ids, feature_set, ref, last):
    """Return (X, y): feature DataFrame and cycle-life Series, both indexed by cell id."""
    rows = {cid: cell_features(cells[cid], feature_set, ref, last) for cid in cell_ids}
    X = pd.DataFrame.from_dict(rows, orient="index")
    y = pd.Series({cid: cells[cid]["cycle_life"] for cid in cell_ids}, name="cycle_life")
    return X, y
