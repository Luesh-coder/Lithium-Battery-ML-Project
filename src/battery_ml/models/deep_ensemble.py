"""Deep ensembles (Lakshminarayanan et al., 2017) for prediction intervals (Weeks 5-6).

Train `ensemble_size` networks that differ only in their random seed: weight
initialization, minibatch order, and (for CNNRegressor) which training cells are held out
for early stopping. Each outputs a mean and a variance and is trained on the Gaussian
negative log-likelihood. The ensemble predicts the uniform mixture of the members'
Gaussians, summarized by its mean and variance [3]:
    mu  = mean_m(mu_m)
    var = mean_m(sigma_m**2 + mu_m**2) - mu**2
        = mean_m(sigma_m**2)   aleatoric: the noise each member expects
        + var_m(mu_m)          epistemic: how much the members disagree
predict_gaussian returns (mu, sqrt(var)) over the target, like the GP's, so both are scored
by battery_ml.evaluation.score_gaussian and turned into intervals in cycles by
battery_ml.evaluation.gaussian_interval.

This module doesn't import torch. A member is any object with fit(curves, y, scalars),
which returns the member, and predict_gaussian(curves, scalars) -> (mu, sigma), such as
battery_ml.models.cnn.CNNRegressor with training loss "gaussian_nll".
"""

import numpy as np


def gaussian_mixture(mus, sigmas):
    """Mean and SD of the uniform mixture of the members' Gaussians.

    `mus` and `sigmas` have shape (n_members, n_cells). Returns (mu, sigma, aleatoric,
    epistemic) per cell, with sigma**2 = aleatoric**2 + epistemic**2.
    """
    mus, sigmas = np.asarray(mus, dtype=float), np.asarray(sigmas, dtype=float)
    aleatoric = np.sqrt(np.mean(sigmas**2, axis=0))
    epistemic = np.std(mus, axis=0)  # population SD: the spread of the mixture's component means
    return mus.mean(axis=0), np.hypot(aleatoric, epistemic), aleatoric, epistemic


class DeepEnsemble:
    def __init__(self, make_member, ensemble_size, seed):
        self.make_member = make_member  # make_member(seed) -> a fresh, unfitted member
        self.ensemble_size = ensemble_size
        self.seed = seed
        self.members = []

    @classmethod
    def from_members(cls, members, seed=None):
        """An ensemble of already fitted members, e.g. loaded from checkpoints."""
        ensemble = cls(None, len(members), seed)
        ensemble.members = list(members)
        return ensemble

    def fit(self, curves, y, scalars=None):
        """Fit member m with seed `seed + m` on the same cells (pass the training split only)."""
        self.members = [self.make_member(self.seed + m).fit(curves, y, scalars) for m in range(self.ensemble_size)]
        return self

    def predict_members(self, curves, scalars=None):
        """Each member's (mu, sigma), as two arrays of shape (ensemble_size, n_cells)."""
        if not self.members:
            raise RuntimeError("fit the ensemble first")
        mus, sigmas = zip(*(member.predict_gaussian(curves, scalars) for member in self.members))
        return np.stack(mus), np.stack(sigmas)

    def predict_gaussian(self, curves, scalars=None):
        """The mixture's (mu, sigma) per cell over the target (log10 cycle life)."""
        mu, sigma, _, _ = gaussian_mixture(*self.predict_members(curves, scalars))
        return mu, sigma
