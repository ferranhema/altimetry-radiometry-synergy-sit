#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Monte Carlo uncertainty of RF-synergy, propagated through both stages (Sect. 6.6 of the paper).

For each of n_draws draws:
    - Gaussian noise with the covariance of the scene inputs (TB, T, S, snow flag) is added to every pixel
      (Cholesky factor of the scene covariance; independent between pixels);
    - the perturbed T and S enter RF-eps together with the standardized backscatter (not perturbed);
      eps' and eps'' are drawn from Gaussians with the mean and SD of the RF-eps trees;
    - the perturbed (TB, T, S, snow flag) and the drawn eps enter RF-sit; the mean and SD of its trees are kept.
The uncertainty combines the spread of the draw means and the mean tree spread:
    sigma = sqrt( SD over draws of the mean ^ 2 + mean over draws of the tree SD ^ 2 ).

monte_carlo_rf_standard applies the same input perturbation to RF-standard (Fig. 22).

Usage:
    from uncertainty import monte_carlo_rf_synergy, monte_carlo_rf_standard
    mean, sigma = monte_carlo_rf_synergy(rf_eps, rf_sit, z, tice, sice, tb, snow_flag, seed=0)
    mean, sigma = monte_carlo_rf_standard(rf_std, tb, tice, sice, snow_flag, seed=0)
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import numpy as np
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def tree_predictions(model, X):
    """Predictions of every tree of a fitted random forest, shape (n_trees, n_samples[, n_outputs])."""
    return np.array([t.predict(X) for t in model.estimators_])


def monte_carlo_rf_synergy(rf_eps, rf_sit, z, tice, sice, tb, snow_flag, n_draws=100, seed=None):
    """
    Args:
        rf_eps, rf_sit: fitted models
        z: standardized backscatter of the domain pixels
        tice: ice temperature in degC (passed to RF-eps in K)
        sice, tb, snow_flag: ice salinity, SMOS TB (K) and snow flag of the same pixels
        n_draws: number of Monte Carlo draws (100 in the paper)
        seed: seed of the random generator
    Returns:
        mean thickness over the draws, uncertainty sigma (both 1-D, m)
    """
    rng = np.random.default_rng(seed)
    x_base = np.column_stack([tb, tice, sice, snow_flag]).astype(float)
    chol = np.linalg.cholesky(np.cov(x_base, rowvar=False))
    n = len(x_base)
    means, sds = np.empty((n_draws, n)), np.empty((n_draws, n))
    for k in range(n_draws):
        x_k = x_base + rng.standard_normal((n, 4)) @ chol.T
        e = tree_predictions(rf_eps, np.column_stack([z, x_k[:, 1] + 273.15, x_k[:, 2]]))
        e_mean, e_sd = e.mean(0), e.std(0)
        x_sit = np.column_stack([x_k, rng.normal(e_mean[:, 0], e_sd[:, 0]), rng.normal(e_mean[:, 1], e_sd[:, 1])])
        t = tree_predictions(rf_sit, x_sit)
        means[k], sds[k] = t.mean(0), t.std(0)
    return means.mean(0), np.sqrt(means.std(0) ** 2 + sds.mean(0) ** 2)


def monte_carlo_rf_standard(rf_std, tb, tice, sice, snow_flag, n_draws=100, seed=None):
    """
    The same design for RF-standard (Fig. 22): the scene-covariance noise is added to (TB, T, S, snow flag) and the
    mean and SD of the RF-standard trees are kept; sigma combines them as for RF-synergy.

    Args:
        rf_std: fitted RF-standard model (inputs TB, T in degC, S, snow flag)
        tb, tice, sice, snow_flag: inputs of the domain pixels
        n_draws, seed: as in monte_carlo_rf_synergy
    Returns:
        mean thickness over the draws, uncertainty sigma (both 1-D, m)
    """
    rng = np.random.default_rng(seed)
    x_base = np.column_stack([tb, tice, sice, snow_flag]).astype(float)
    chol = np.linalg.cholesky(np.cov(x_base, rowvar=False))
    n = len(x_base)
    means, sds = np.empty((n_draws, n)), np.empty((n_draws, n))
    for k in range(n_draws):
        t = tree_predictions(rf_std, x_base + rng.standard_normal((n, 4)) @ chol.T)
        means[k], sds[k] = t.mean(0), t.std(0)
    return means.mean(0), np.sqrt(means.std(0) ** 2 + sds.mean(0) ** 2)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
