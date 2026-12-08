"""Built-in cost functions."""
import numpy as np

from FoKL.cost_functions.base import CostFunction, register_cost


@register_cost
class RMSE(CostFunction):
    """Root mean squared error between the model mean and the data."""

    name = "rmse"

    def __call__(self, mean, data, bounds=None, modells=None, sigsqd=None):
        residual = np.ravel(mean) - np.ravel(data)
        return float(np.sqrt(np.mean(residual ** 2)))


@register_cost
class Coverage(CostFunction):
    """Fraction of data points that fall inside the model's 95% bounds (1.0 means every point is covered)."""

    name = "coverage"
    needs_bounds = True

    def __call__(self, mean, data, bounds=None, modells=None, sigsqd=None):
        if bounds is None:
            raise ValueError("The 'coverage' cost needs the model's bounds.")
        y = np.ravel(data)
        inside = (y >= bounds[:, 0]) & (y <= bounds[:, 1])
        return float(np.mean(inside))


@register_cost
class NegativeLogLikelihood(CostFunction):
    """
    Negative log-likelihood of the data, averaged over the posterior draws. Each draw i gives the Gaussian likelihood
    of the data with mean modells[:, i] and variance sigsqd[i]:

        nll_i = (n/2) log(2 pi sigsqd_i) + sum_j (data_j - modells[j, i])^2 / (2 sigsqd_i)

    The cost is the mean of nll_i over the draws (lower is better). It uses the draws from the sampler, so it is
    available for every sampler, after 'fit'.
    """

    name = "nll"
    needs_draws = True

    def __call__(self, mean, data, bounds=None, modells=None, sigsqd=None):
        if modells is None or sigsqd is None:
            raise ValueError("The 'nll' cost needs the draws ('modells') and their sigsqd.")
        y = np.reshape(np.asarray(data, dtype=float), (-1, 1))
        s = np.ravel(np.asarray(sigsqd, dtype=float))
        n = y.shape[0]
        sse = np.sum((y - np.asarray(modells, dtype=float)) ** 2, axis=0)  # one per draw
        nll = 0.5 * n * np.log(2 * np.pi * s) + sse / (2 * s)
        return float(np.mean(nll))
