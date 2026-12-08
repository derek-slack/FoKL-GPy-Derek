"""Hamiltonian Monte Carlo sampler for the betas, with the zero-mean prior.

Each step moves beta with one HMC transition that targets the same conditional posterior p(beta | sigsqd, tausqd, data)
as the Gibbs beta draw. sigsqd and tausqd are then drawn from the same conjugate conditionals as the Gibbs sampler, so
'hmc' and 'gibbs' target the same joint posterior and differ only in how beta moves.
"""
import math

import numpy as np

from FoKL.samplers.base import (Draw, SampleResult, Sampler, draw_sigsqd_zero_mean, draw_tausqd_zero_mean,
                                zero_mean_constants, zero_mean_evidence)
from FoKL.samplers.registry import register_sampler


@register_sampler
class HMCSampler(Sampler):
    """HMC for beta with identity mass matrix.

    Options:
        step_size (float):      leapfrog step size in units of the posterior standard deviation along the stiffest
                                direction. Must be below 2 for a stable integrator. Smaller values accept more often.
        leapfrog_steps (int):   number of leapfrog steps per transition.
    """

    name = "hmc"
    default_options = {"step_size": 0.5, "leapfrog_steps": 10}

    def __init__(self, **options):
        super().__init__(**options)
        if not 0 < float(self.options["step_size"]) < 2:
            raise ValueError("HMC option 'step_size' must be in (0, 2).")
        if int(self.options["leapfrog_steps"]) < 1:
            raise ValueError("HMC option 'leapfrog_steps' must be at least 1.")
        self.acceptance_rate = None  # set by 'finalize' after each call to 'sample'

    def initialize(self, problem):
        state = zero_mean_constants(problem)
        state.sigsqd = problem.sigsqd0
        state.tausqd = problem.tausqd0
        state.beta = np.reshape(state.betahat, -1)  # start the chain at the least-squares estimate
        state.Xty_flat = np.reshape(state.Xty, -1)
        state.dtd_scalar = float(np.reshape(state.dtd, -1)[0])
        state.n_accept = 0
        return state

    # ---- potential energy U(q) = -log p(q | sigsqd, tausqd, data) and its gradient (up to a constant) -----------
    @staticmethod
    def _potential(state, q, sigsqd, tausqd):
        sse = state.dtd_scalar - 2 * q.dot(state.Xty_flat) + q.dot(state.XtX.dot(q))
        return (sse + q.dot(q) / tausqd) / (2 * sigsqd)

    @staticmethod
    def _gradient(state, q, sigsqd, tausqd):
        return (state.XtX.dot(q) - state.Xty_flat + q / tausqd) / sigsqd

    def _transition(self, state, beta, sigsqd, tausqd):
        """One HMC transition for beta. Returns (new_beta, accepted)."""
        # The Hessian of U is (XtX + I/tausqd) / sigsqd, whose largest eigenvalue is known from the eigenvalues of XtX.
        hessian_max = (np.max(state.Lamb) + 1 / tausqd) / sigsqd
        eps = float(self.options["step_size"]) / math.sqrt(hessian_max)
        L = int(self.options["leapfrog_steps"])

        p0 = np.random.normal(loc=0, scale=1, size=beta.shape)
        q = beta.copy()
        p = p0 - eps / 2 * self._gradient(state, q, sigsqd, tausqd)
        for i in range(L):
            q = q + eps * p
            if i < L - 1:
                p = p - eps * self._gradient(state, q, sigsqd, tausqd)
        p = p - eps / 2 * self._gradient(state, q, sigsqd, tausqd)

        current_H = self._potential(state, beta, sigsqd, tausqd) + p0.dot(p0) / 2
        proposed_H = self._potential(state, q, sigsqd, tausqd) + p.dot(p) / 2
        if np.log(np.random.uniform()) < current_H - proposed_H:
            return q, True
        return beta, False

    def step(self, problem, state, k):
        beta, accepted = self._transition(state, state.beta, state.sigsqd, state.tausqd)
        state.n_accept += int(accepted)
        state.beta = beta

        # Conjugate conditionals, identical to the Gibbs sampler (converted to plain floats here)
        sigsqd = float(np.reshape(draw_sigsqd_zero_mean(problem, state, beta, state.tausqd), -1)[0])
        tausqd = float(np.reshape(draw_tausqd_zero_mean(problem, state, beta, sigsqd), -1)[0])
        state.sigsqd, state.tausqd = sigsqd, tausqd
        return state, Draw(beta=beta, sigsqd=sigsqd, tausqd=tausqd)

    def finalize(self, problem, state, betas, sigs, taus, lik):
        ev, X = zero_mean_evidence(problem, state)
        self.acceptance_rate = state.n_accept / max(len(betas), 1)
        return SampleResult(betas=betas, sigs=sigs, taus=taus, betahat=state.betahat, X=X, ev=ev)
