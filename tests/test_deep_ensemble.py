import numpy as np
import pytest

from battery_ml.models.deep_ensemble import DeepEnsemble, gaussian_mixture, median_epochs


def test_mixture_mean_and_variance():
    rng = np.random.default_rng(0)
    mus, sigmas = rng.normal(3, 0.1, (5, 7)), rng.uniform(0.02, 0.1, (5, 7))
    mu, sigma, aleatoric, epistemic = gaussian_mixture(mus, sigmas)
    np.testing.assert_allclose(mu, mus.mean(axis=0))
    np.testing.assert_allclose(sigma**2, np.mean(sigmas**2 + mus**2, axis=0) - mu**2)  # as in [3]
    np.testing.assert_allclose(sigma**2, aleatoric**2 + epistemic**2)


def test_mixture_matches_samples():
    mus, sigmas = np.array([[2.9], [3.0], [3.2]]), np.array([[0.05], [0.1], [0.08]])
    rng = np.random.default_rng(1)
    member = rng.integers(0, 3, 400_000)
    draws = rng.normal(mus[member, 0], sigmas[member, 0])
    mu, sigma, _, _ = gaussian_mixture(mus, sigmas)
    assert mu[0] == pytest.approx(draws.mean(), abs=1e-3)
    assert sigma[0] == pytest.approx(draws.std(), rel=5e-3)


def test_identical_members_have_no_epistemic_spread():
    mus, sigmas = np.tile([[2.8, 3.1]], (4, 1)), np.tile([[0.05, 0.07]], (4, 1))
    mu, sigma, aleatoric, epistemic = gaussian_mixture(mus, sigmas)
    np.testing.assert_allclose(epistemic, 0, atol=1e-12)
    np.testing.assert_allclose(sigma, [0.05, 0.07])
    np.testing.assert_allclose(mu, [2.8, 3.1])


class ConstantMember:
    """Predicts N(seed, 1) for every cell; records what it was fit on."""

    def __init__(self, seed):
        self.seed = seed

    def fit(self, curves, y, scalars=None):
        self.n_fit = len(y)
        return self

    def predict_gaussian(self, curves, scalars=None):
        n = len(curves)
        return np.full(n, float(self.seed)), np.ones(n)


def test_members_get_consecutive_seeds_and_are_mixed():
    ensemble = DeepEnsemble(ConstantMember, ensemble_size=3, seed=10).fit(np.zeros((6, 1, 4)), np.zeros(6))
    assert [m.seed for m in ensemble.members] == [10, 11, 12]
    assert all(m.n_fit == 6 for m in ensemble.members)

    mus, sigmas = ensemble.predict_members(np.zeros((2, 1, 4)))
    assert mus.shape == sigmas.shape == (3, 2)
    mu, sigma = ensemble.predict_gaussian(np.zeros((2, 1, 4)))
    np.testing.assert_allclose(mu, [11, 11])
    np.testing.assert_allclose(sigma**2, [1 + 2 / 3, 1 + 2 / 3])  # mean member variance + variance of seeds


class EarlyStoppingMember(ConstantMember):
    """Its early stopping picks epoch BEST[seed]; built with `epochs`, it trains that long."""

    BEST = {0: 40, 1: 12, 2: 250, 3: 90, 4: 300}

    def __init__(self, seed, epochs=None):
        super().__init__(seed)
        self.epochs = epochs

    def fit(self, curves, y, scalars=None):
        self.best_epoch = self.BEST[self.seed] if self.epochs is None else self.epochs
        return super().fit(curves, y, scalars)


def test_median_epochs():
    assert median_epochs([40, 12, 250, 90, 300]) == 90
    assert median_epochs([10, 21]) == 16  # even count: rounded mean of the middle two
    assert median_epochs([0]) == 1


def test_refit_trains_every_member_for_the_median_best_epoch():
    ensemble = DeepEnsemble(EarlyStoppingMember, ensemble_size=5, seed=0, refit=True)
    ensemble.fit(np.zeros((6, 1, 4)), np.zeros(6))
    assert [m.best_epoch for m in ensemble.selection_members] == [40, 12, 250, 90, 300]
    assert ensemble.epochs == 90  # one short-stopping member (12) doesn't drag it down
    assert [m.epochs for m in ensemble.members] == [90] * 5
    assert [m.seed for m in ensemble.members] == [0, 1, 2, 3, 4]  # same seeds as the first round
    assert all(m is not s for m, s in zip(ensemble.members, ensemble.selection_members))


def test_without_refit_members_keep_their_early_stopping():
    ensemble = DeepEnsemble(EarlyStoppingMember, ensemble_size=3, seed=0).fit(np.zeros((6, 1, 4)), np.zeros(6))
    assert [m.best_epoch for m in ensemble.members] == [40, 12, 250]
    assert ensemble.selection_members == [] and ensemble.epochs is None


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        DeepEnsemble(ConstantMember, 2, 0).predict_gaussian(np.zeros((1, 1, 4)))


def test_cnn_ensemble_end_to_end():
    pytest.importorskip("torch")
    from test_cnn import ARCH, TRAINING

    from conftest import make_cell
    from battery_ml.features import network_inputs
    from battery_ml.models.cnn import CNNRegressor

    cells = {f"b1c{i}": make_cell(i) for i in range(30)}
    for cell in cells.values():
        cell["cycle_life"] = 0.1 / (cell["summary"]["QD"][0] - cell["summary"]["QD"][1])
    curves, scalars, y = network_inputs(cells, list(cells), 10, 100, "variance")
    assert curves.shape == (30, 1, 1000) and scalars.shape == (30, 1)

    training = {**TRAINING, "epochs": 15, "loss": "gaussian_nll"}
    ensemble = DeepEnsemble(lambda seed: CNNRegressor(ARCH, training, seed, device="cpu"), 3, seed=0)
    ensemble.fit(curves[:24], np.log10(y[:24]), scalars[:24])
    # different seeds hold out different training cells for early stopping
    assert len({tuple(m.val_index) for m in ensemble.members}) == 3

    mus, sigmas = ensemble.predict_members(curves[24:], scalars[24:])
    mu, sigma, aleatoric, epistemic = gaussian_mixture(mus, sigmas)
    assert np.all(epistemic > 0)  # the members disagree
    assert np.all(sigma >= sigmas.min(axis=0))
    np.testing.assert_allclose(ensemble.predict_gaussian(curves[24:], scalars[24:]), (mu, sigma))

    # refit: the same members' early stopping picks the length, then each trains on all 24 cells
    def make_member(seed, epochs=None):
        config = training if epochs is None else {**training, "epochs": epochs, "val_fraction": 0}
        return CNNRegressor(ARCH, config, seed, device="cpu")

    refit = DeepEnsemble(make_member, 3, seed=0, refit=True).fit(curves[:24], np.log10(y[:24]), scalars[:24])
    assert refit.epochs == median_epochs([m.best_epoch for m in ensemble.members])
    for member in refit.members:
        assert len(member.val_index) == 0 and len(member.history) == member.best_epoch == refit.epochs
        np.testing.assert_allclose(member.scalers["target"][0].ravel(), np.log10(y[:24]).mean())  # fit on all 24
    mu_refit, sigma_refit = refit.predict_gaussian(curves[24:], scalars[24:])
    assert np.isfinite(mu_refit).all() and np.all(sigma_refit > 0)
