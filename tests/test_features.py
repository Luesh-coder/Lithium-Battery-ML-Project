import numpy as np
import pytest

from battery_ml.features import FEATURE_SETS, build_feature_table, clean_qd, delta_q, delta_q_curves, qd_glitches


@pytest.mark.parametrize("feature_set,n_features", [("variance", 1), ("discharge", 6), ("full", 9)])
@pytest.mark.parametrize("ref,last", [(10, 100), (2, 10)])
def test_feature_table_shapes(cells, feature_set, n_features, ref, last):
    X, y = build_feature_table(cells, list(cells), feature_set, ref, last)
    assert X.shape == (len(cells), n_features)
    assert np.isfinite(X.to_numpy()).all()
    assert (y.index == X.index).all()


def test_delta_q_is_curve_difference(cells):
    cell = cells["b1c0"]
    # cycles start at 1, so cycle k is curve row k - 1
    np.testing.assert_allclose(delta_q(cell, 10, 100), cell["Qdlin"][99] - cell["Qdlin"][9], atol=1e-6)
    np.testing.assert_allclose(delta_q(cell, 1, 120), cell["Qdlin"][119] - cell["Qdlin"][0], atol=1e-6)


@pytest.mark.parametrize("ref,last", [(10, 121), (10, 500), (0, 100)])
def test_delta_q_rejects_unkept_cycles(cells, ref, last):
    with pytest.raises(ValueError):
        delta_q(cells["b1c0"], ref, last)


def test_delta_q_curves_shape(cells):
    assert delta_q_curves(cells, list(cells), 10, 100).shape == (len(cells), 1, 1000)


def test_unknown_feature_set(cells):
    assert "bogus" not in FEATURE_SETS
    with pytest.raises(ValueError):
        build_feature_table(cells, list(cells), "bogus", 10, 100)


def fading_qd(n=100, seed=0):
    """QD for cycles 1..n: about 1.07 Ah, slow fade, cycle-to-cycle noise, a +1% recovery step."""
    rng = np.random.default_rng(seed)
    cycles = np.arange(1, n + 1)
    qd = 1.07 - 2e-5 * cycles + 5e-4 * rng.standard_normal(n)
    qd[50:] += 0.01  # capacity recovery after a rest
    return qd


def test_clean_qd_replaces_single_cycle_glitches():
    qd = fading_qd()
    glitched = qd.copy()
    glitched[[11, 39, 60]] = [1.539, 2.884, 0.3]  # b1c0 / b1c18 style spikes and a dropout
    cleaned, glitch = clean_qd(glitched)
    np.testing.assert_array_equal(np.flatnonzero(glitch), [11, 39, 60])
    np.testing.assert_allclose(cleaned[[11, 39, 60]], qd[[11, 39, 60]], atol=0.012)
    np.testing.assert_array_equal(cleaned[~glitch], glitched[~glitch])


def test_clean_qd_leaves_real_fade_alone():
    qd = fading_qd()
    knee = np.concatenate([np.full(60, 1.07), 1.07 - 0.004 * np.arange(1, 41) ** 1.2])  # fast fade, like b2c1
    for series in (qd, knee):
        cleaned, glitch = clean_qd(series)
        assert not glitch.any()
        np.testing.assert_array_equal(cleaned, series)


def test_clean_qd_catches_glitches_at_either_end():
    qd = fading_qd()
    qd[0], qd[-1] = 2.0, 0.1
    _, glitch = clean_qd(qd)
    assert glitch[0] and glitch[-1] and glitch.sum() == 2


def test_qd_features_ignore_a_glitch_and_later_cycles(cells):
    clean = cells["b1c0"]
    glitched = {**clean, "summary": {**clean["summary"], "QD": clean["summary"]["QD"].copy()}}
    glitched["summary"]["QD"][[39, 100]] = [2.884, 3.0]  # cycle 40, and cycle 101 (after the window)
    for feature_set in ("discharge", "full"):
        X, _ = build_feature_table({"clean": clean, "glitched": glitched}, ["clean", "glitched"], feature_set, 10, 100)
        np.testing.assert_allclose(X.loc["glitched"], X.loc["clean"], rtol=1e-9)

    # cleaning uses only cycles up to `last`: dropping every later cycle changes nothing
    s = clean["summary"]
    cut = {**clean, "summary": {k: v[s["cycle"] <= 100] for k, v in s.items()}}
    X, _ = build_feature_table({"clean": clean, "cut": cut}, ["clean", "cut"], "full", 10, 100)
    np.testing.assert_allclose(X.loc["cut"], X.loc["clean"], rtol=1e-9)

    report = qd_glitches({"glitched": glitched}, last=100)
    assert report[["cell_id", "cycle"]].values.tolist() == [["glitched", 40]]
    assert report["qd"].iloc[0] == pytest.approx(2.884)


def test_qd_cycle_1_is_left_out(cells):
    """Batch 1 logs QD = 0 Ah at cycle 1. No feature uses cycle 1, so it is not reported as a
    glitch, and it can't drag down the neighbor median that checks cycle 2."""
    clean = cells["b1c0"]

    def with_qd(edit):
        qd = clean["summary"]["QD"].copy()
        edit(qd)
        return {**clean, "summary": {**clean["summary"], "QD": qd}}

    zero = with_qd(lambda qd: qd.__setitem__(0, 0.0))
    assert qd_glitches({"zero": zero}, last=100).empty
    for feature_set in ("discharge", "full"):
        X, _ = build_feature_table({"clean": clean, "zero": zero}, ["clean", "zero"], feature_set, 10, 100)
        np.testing.assert_allclose(X.loc["zero"], X.loc["clean"], rtol=1e-9)

    # a cycle-2 dropout 6% low: with the 0 Ah cycle 1 among its neighbors it would be missed
    def zero_and_dropout(qd):
        qd[0] = 0.0
        qd[1] *= 0.94

    report = qd_glitches({"dropout": with_qd(zero_and_dropout)}, last=100)
    assert report[["cell_id", "cycle"]].values.tolist() == [["dropout", 2]]
