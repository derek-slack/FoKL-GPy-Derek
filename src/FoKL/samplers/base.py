"""
Shared director for every FoKL sampler.

A sampler draws the beta coefficients (plus the observation variance 'sigsqd' and the prior variance 'tausqd') of a
model whose design matrix has already been built. Every sampler is a subclass of 'Sampler' and only implements three
hooks, so all samplers share one call structure:

    initialize(problem) -> state                      once per call: constants computed from the design matrix
    step(problem, state, k) -> (state, Draw)          one posterior draw (k is the draw index)
    finalize(problem, state, betas, sigs, taus, lik)  evidence and trimmed design matrix -> SampleResult

'Sampler.sample(problem)' is the director: it runs the hooks in that order, stores the draws, and returns a
'SampleResult'. Samplers differ only in their hooks and in their options (see 'default_options').
"""
import math
import warnings
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.linalg import eigh


@dataclass
class SamplingProblem:
    """Everything a sampler needs, and nothing model-specific.

    Attributes:
        X (ndarray):        design matrix (rows = data points, columns = basis-function products, intercept first).
        data (ndarray):     observations, column vector (n x 1).
        n_terms (int):      number of model terms (excluding the intercept); the sampler draws 'n_terms + 1' betas.
        draws (int):        total number of draws, including burn-in (the caller discards the burn-in).
        a, b (float):       inverse-gamma shape and scale of the observation variance 'sigsqd'.
        atau, btau (float): inverse-gamma shape and scale of the prior variance 'tausqd'.
        sigsqd0 (float):    starting value of 'sigsqd'.
        tausqd0 (float):    starting value of 'tausqd'.
        dtd (ndarray):      optional precomputed data.T @ data (used for very large datasets).
        mu_old, Sigma_old:  warm prior (mean and covariance of the previous model). Only the update sampler uses them.
    """
    X: np.ndarray
    data: np.ndarray
    n_terms: int
    draws: int
    a: float
    b: float
    atau: float
    btau: float
    sigsqd0: float
    tausqd0: float
    dtd: np.ndarray = None
    mu_old: object = None
    Sigma_old: object = None


@dataclass
class Draw:
    """One posterior draw returned by 'Sampler.step'."""
    beta: np.ndarray
    sigsqd: float
    tausqd: float
    lik: float = None  # log-likelihood of the draw, for samplers that report it per draw


@dataclass
class SampleResult:
    """Output of 'Sampler.sample'.

    betas (draws x (n_terms+1)), sigs and taus (draws x 1) are returned in full (burn-in included).
    betahat is the least-squares estimate (None if the sampler does not compute it). X is the design matrix trimmed to
    the columns the caller should carry into the next term-selection step. ev is the evidence (BIC-style, smaller is
    better).
    """
    betas: np.ndarray
    sigs: np.ndarray
    taus: np.ndarray
    betahat: np.ndarray
    X: np.ndarray
    ev: float


class Sampler:
    """Base class: validates options and runs the shared director. Subclasses implement the hooks."""

    name = None  # registry key, set by subclasses
    default_options = {}  # option name -> default value; unknown options are rejected
    supports_downselect = True  # False if the sampler breaks when terms are removed from the model
    stores_burnin = False  # True if 'fit_terms' returns the burn-in draws as well (see FoKL.evaluate)

    def __init__(self, **options):
        unexpected = sorted(set(options) - set(self.default_options))
        if unexpected:
            raise ValueError(f"Unexpected option(s) for sampler '{self.name}': {unexpected}. "
                             f"Expected one of {sorted(self.default_options)}.")
        self.options = {**self.default_options, **options}

    def __repr__(self):
        return f"{type(self).__name__}({self.options})"

    # ---- the director -------------------------------------------------------------------------------------------
    def sample(self, problem):
        """Run the chain: initialize, then 'problem.draws' steps, then finalize. Returns a 'SampleResult'."""
        n_draws = int(problem.draws)
        p = problem.n_terms + 1
        betas = np.zeros((n_draws, p))
        sigs = np.zeros((n_draws, 1))
        taus = np.zeros((n_draws, 1))
        lik = np.zeros((n_draws, 1))

        state = self.initialize(problem)
        for k in range(n_draws):
            state, draw = self.step(problem, state, k)
            betas[k, :] = np.reshape(np.asarray(draw.beta), -1)
            sigs[k] = _scalar(draw.sigsqd)
            taus[k] = _scalar(draw.tausqd)
            if draw.lik is not None:
                lik[k] = _scalar(draw.lik)
        return self.finalize(problem, state, betas, sigs, taus, lik)

    # ---- the fit itself (sampler-specific parts) ----------------------------------------------------------------
    def start_values(self, model, data):
        """
        Starting values and data-dependent constants for the zero-mean samplers: 'sigsqd0' and 'tausqd0' (the modes
        of their priors) and 'dtd' = data' @ data. For very large datasets 'dtd' is accumulated one point at a time,
        in 64-bit, since converting all of 'data' at once could exhaust memory.
        """
        sigsqd0 = model.b / (1 + model.a)
        tausqd0 = model.btau / (1 + model.atau)

        dtd = np.transpose(data).dot(data)

        # Check for large datasets, where 'dtd=inf' is common and causes bug 'betas=nan', by only converting one
        # point to 64-bit at a time since there is likely not enough memory to convert all of 'data' to 64-bit:
        if dtd[0][0] == math.inf and data.dtype != np.float64:
            # Converting one point at a time to limit memory use:
            dtd = 0
            for i in range(data.shape[0]):
                data_i = np.array(data[i], dtype=np.float64)
                dtd += data_i ** 2  # manually calculated inner dot product
            dtd = np.array([dtd])  # to align with dimensions of 'np.transpose(data).dot(data)' such that dtd[0][0]
        if dtd[0][0] == math.inf:
            warnings.warn("The dataset is too large such that the inner product of the output 'data' vector is "
                          "Inf. This will likely cause values in 'betas' to be Nan.", category=UserWarning)

        return SimpleNamespace(sigsqd0=sigsqd0, tausqd0=tausqd0, dtd=dtd)

    def fit_terms(self, model, inputs, data):
        """
        Default term search: forward selection on the model, with this sampler's starting values. Returns the kept
        draws of betas and sigsqd (burn-in discarded), the interaction matrix and the evidence values.
        """
        start = self.start_values(model, data)
        betas, sigs, mtx, evs = model._forward_selection(inputs, data, start.dtd, start.sigsqd0, start.tausqd0)
        return betas[-model.draws::, :], sigs[-model.draws::, :], mtx, evs  # discard 'burnin'

    # ---- hooks (implemented by each sampler) --------------------------------------------------------------------
    def initialize(self, problem):
        raise NotImplementedError

    def step(self, problem, state, k):
        raise NotImplementedError

    def finalize(self, problem, state, betas, sigs, taus, lik):
        raise NotImplementedError


def _scalar(x):
    """First element of 'x' as a plain scalar (samplers sometimes return 1x1 arrays)."""
    return np.asarray(x).reshape(-1)[0]


# =======================================================================================================================
# Helpers shared by the samplers with the zero-mean prior beta ~ N(0, sigsqd * tausqd * I).
# =======================================================================================================================

def zero_mean_constants(problem):
    """Constants that do not change across draws: XtX, Xty, eigendecomposition, least-squares betahat, shapes."""
    X, data, mmtx = problem.X, problem.data, problem.n_terms
    c = SimpleNamespace()
    c.XtX = np.transpose(X).dot(X)
    c.Xty = np.transpose(X).dot(data)
    # See the link: https://stackoverflow.com/questions/8765310/scipy-linalg-eig-return-complex-eigenvalues-for-covariance-matrix
    c.Lamb, c.Q = eigh(c.XtX)  # scipy eigh avoids imaginary values from numerical error
    c.Lamb_inv = np.diag(1 / c.Lamb)
    c.betahat = c.Q.dot(c.Lamb_inv).dot(np.transpose(c.Q)).dot(c.Xty)
    c.n = len(data)
    c.astar = problem.a + 1 + c.n / 2 + (mmtx + 1) / 2  # shape for the precision 1/sigsqd
    c.atau_star = problem.atau + mmtx / 2  # shape for the precision 1/tausqd
    c.dtd = problem.dtd if problem.dtd is not None else np.transpose(data).dot(data)
    return c


def draw_sigsqd_zero_mean(problem, c, beta, tausqd):
    """Conditional draw of sigsqd given beta and tausqd (inverse gamma). NaN if the scale is negative."""
    bcol = np.transpose([beta])
    bstar = problem.b + 0.5 * (beta.dot(c.XtX.dot(bcol)) - 2 * beta.dot(c.Xty) + c.dtd +
                               beta.dot(bcol) / tausqd)
    # Returning a 'not a number' constant if bstar is negative, which would cause np.random.gamma to return a ValueError
    if bstar < 0:
        return np.nan
    return 1 / np.random.gamma(c.astar, 1 / bstar)


def draw_tausqd_zero_mean(problem, c, beta, sigsqd):
    """Conditional draw of tausqd given beta and sigsqd (inverse gamma)."""
    btau_star = (1 / (2 * sigsqd)) * (beta.dot(np.reshape(beta, (len(beta), 1)))) + problem.btau
    return 1 / np.random.gamma(c.atau_star, 1 / btau_star)


def zero_mean_evidence(problem, c):
    """Least-squares evidence (BIC-style) and the design matrix trimmed to the model's columns."""
    X, data, mmtx = problem.X, problem.data, problem.n_terms
    siglik = np.var(data - np.matmul(X, c.betahat))
    lik = -(c.n / 2) * np.log(siglik) - (c.n - 1) / 2
    ev = (mmtx + 1) * np.log(c.n) - 2 * np.max(lik)
    return ev, X[:, 0:mmtx + 1]
