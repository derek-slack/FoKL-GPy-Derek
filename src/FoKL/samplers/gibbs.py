"""Gibbs sampler with the zero-mean prior: alternates beta | (sigsqd, tausqd), sigsqd | beta, tausqd | (beta, sigsqd)."""
import numpy as np

from FoKL.samplers.base import (Draw, SampleResult, Sampler, draw_sigsqd_zero_mean, draw_tausqd_zero_mean,
                                zero_mean_constants, zero_mean_evidence)
from FoKL.samplers.registry import register_sampler


@register_sampler
class GibbsSampler(Sampler):
    """Exact Gibbs sweeps. No options."""

    name = "gibbs"
    default_options = {}

    def initialize(self, problem):
        state = zero_mean_constants(problem)
        state.sigsqd = problem.sigsqd0
        state.tausqd = problem.tausqd0
        return state

    def step(self, problem, state, k):
        mmtx = problem.n_terms
        sigsqd, tausqd = state.sigsqd, state.tausqd

        # Draw betas given sigsqd and tausqd
        Lamb_tausqd = np.diag(state.Lamb) + (1 / tausqd) * np.identity(mmtx + 1)
        Lamb_tausqd_inv = np.diag(1 / np.diag(Lamb_tausqd))
        mun = state.Q.dot(Lamb_tausqd_inv).dot(np.transpose(state.Q)).dot(state.Xty)
        S = state.Q.dot(np.diag(np.diag(Lamb_tausqd_inv) ** (1 / 2)))
        vec = np.random.normal(loc=0, scale=1, size=(mmtx + 1, 1))  # drawing from normal distribution
        beta = np.reshape(np.transpose(mun + sigsqd ** (1 / 2) * (S).dot(vec)), -1)

        # Draw sigsqd given beta and tausqd, then tausqd given beta and the new sigsqd
        sigsqd = draw_sigsqd_zero_mean(problem, state, beta, tausqd)
        tausqd = draw_tausqd_zero_mean(problem, state, beta, sigsqd)

        state.sigsqd, state.tausqd = sigsqd, tausqd
        return state, Draw(beta=beta, sigsqd=sigsqd, tausqd=tausqd)

    def finalize(self, problem, state, betas, sigs, taus, lik):
        ev, X = zero_mean_evidence(problem, state)
        return SampleResult(betas=betas, sigs=sigs, taus=taus, betahat=state.betahat, X=X, ev=ev)
