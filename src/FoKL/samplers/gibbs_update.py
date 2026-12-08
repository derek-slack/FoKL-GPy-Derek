"""Gibbs sampler for updating a previously built model ('Xin' mode).

The beta prior is the posterior of the previous model, N(mu_old, Sigma_old), instead of the zero-mean prior. Three cases
are handled, chosen from the shape of the previous model's mean 'mu_old':
    1) no previous model: zero-mean prior, as in the 'gibbs' sampler (with tausqd started at 1/sigsqd0);
    2) previous model has the same number of terms: all betas drawn under the warm prior;
    3) previous model has fewer terms: the old betas under the warm prior and the new betas under a zero-mean prior.
"""
import itertools
import math
import warnings
from types import SimpleNamespace

import numpy as np
from numpy import linalg as LA
from scipy.linalg import eigh

from FoKL.samplers.base import Draw, SampleResult, Sampler, SamplingProblem
from FoKL.samplers.registry import register_sampler


@register_sampler
class GibbsUpdateSampler(Sampler):
    """Gibbs sweeps under the previous model's prior. No options."""

    name = "gibbs_update"
    default_options = {}
    # The warm-prior update assumes a fixed set of old terms; dropping betas breaks the prior, so no term removal.
    supports_downselect = False
    stores_burnin = True  # 'fit_terms' returns all draws, burn-in included, as the update model always has

    # ---- hooks ---------------------------------------------------------------------------------------------------
    def initialize(self, problem):
        mmtx = problem.n_terms
        mu_old = problem.mu_old
        state = SimpleNamespace(sigsqd=problem.sigsqd0, n=len(problem.data), X=problem.X)
        if np.size(mu_old) == 0:
            state.case = 1
            self._init_new(problem, state)
        elif np.shape(mu_old)[1] == mmtx + 1:
            state.case = 2
            self._init_same(problem, state)
        elif np.shape(mu_old)[1] < mmtx + 1:
            state.case = 3
            self._init_expand(problem, state)
        else:
            raise ValueError("The previous model has more terms than the design matrix, so no update case applies.")
        return state

    def step(self, problem, state, k):
        return {1: self._step_new, 2: self._step_same, 3: self._step_expand}[state.case](problem, state)

    def finalize(self, problem, state, betas, sigs, taus, lik):
        mmtx = problem.n_terms
        ev = (mmtx + 1) * np.log(state.n) - 2 * (np.max(lik) if state.case == 1 else max(lik))
        X = state.X[:, 0:mmtx]  # updated X matrix, not differentiated between old and new terms
        if state.case == 1:
            return SampleResult(betas=betas, sigs=sigs, taus=taus, betahat=state.betahat, X=X, ev=ev)
        # cases 2 and 3 have always returned a numpy matrix for betas; kept so downstream code behaves the same
        return SampleResult(betas=np.asmatrix(betas), sigs=sigs, taus=taus, betahat=None, X=X, ev=ev)

    # ---- case 1: new model (zero-mean prior) ---------------------------------------------------------------------
    @staticmethod
    def _init_new(problem, state):
        mmtx, data, X = problem.n_terms, problem.data, problem.X
        # initialize tausqd at the mode of its prior: the inverse of the mode of sigma squared
        state.tausqd = 1 / problem.sigsqd0
        state.XtX = np.transpose(X).dot(X)
        state.Xty = np.transpose(X).dot(data)
        # See the link: https://stackoverflow.com/questions/8765310/scipy-linalg-eig-return-complex-eigenvalues-for-covariance-matrix
        state.Lamb, state.Q = eigh(state.XtX)  # scipy eigh avoids imaginary values from numerical error
        Lamb_inv = np.diag(1 / state.Lamb)
        state.betahat = state.Q.dot(Lamb_inv).dot(np.transpose(state.Q)).dot(state.Xty)
        # This is sum squared error, not just squared error or L2 Norm
        state.squerr = LA.norm(data - X.dot(state.betahat)) ** 2
        state.astar = problem.a + 1 + len(data) / 2 + (mmtx + 1) / 2
        state.atau_star = problem.atau + mmtx / 2
        state.dtd = np.transpose(data).dot(data)

    def _step_new(self, problem, state):
        mmtx = problem.n_terms
        sigsqd, tausqd = state.sigsqd, state.tausqd

        Lamb_tausqd = np.diag(state.Lamb) + (1 / tausqd) * np.identity(mmtx + 1)
        Lamb_tausqd_inv = np.diag(1 / np.diag(Lamb_tausqd))
        mun = state.Q.dot(Lamb_tausqd_inv).dot(np.transpose(state.Q)).dot(state.Xty)
        S = state.Q.dot(np.diag(np.diag(Lamb_tausqd_inv) ** (1 / 2)))
        vec = np.random.normal(loc=0, scale=1, size=(mmtx + 1, 1))
        beta = np.reshape(np.transpose(mun + sigsqd ** (1 / 2) * (S).dot(vec)), -1)

        # Log-likelihood of this draw (for the evidence), with the sigsqd from before this step
        comp1 = -(state.n / 2) * np.log(sigsqd)
        comp2 = np.transpose(state.betahat) - beta
        comp3 = state.betahat - np.reshape(beta, (len(beta), 1))
        lik = comp1 - (state.squerr + comp2.dot(state.XtX).dot(comp3)) / (2 * sigsqd)

        # Hold beta and tausqd constant, calculate sigsqd
        vecc = mun - np.reshape(beta, (len(beta), 1))
        comp1 = 0.5 * np.transpose(vecc)
        comp2 = (state.XtX + (1 / tausqd) * np.identity(mmtx + 1)).dot(vecc)
        comp3 = 0.5 * np.transpose(mun).dot(state.Xty)
        bstar = problem.b + comp1.dot(comp2) + 0.5 * state.dtd - comp3
        sigsqd = math.nan if bstar < 0 else 1 / np.random.gamma(state.astar, 1 / bstar)

        # Hold beta and sigsqd constant, calculate tausqd
        btau_star = (1 / (2 * sigsqd)) * (beta.dot(np.reshape(beta, (len(beta), 1)))) + problem.btau
        tausqd = 1 / np.random.gamma(state.atau_star, 1 / btau_star)

        state.sigsqd, state.tausqd = sigsqd, tausqd
        return state, Draw(beta=beta, sigsqd=sigsqd, tausqd=tausqd, lik=lik)

    # ---- case 2: same number of terms as the previous model (warm prior) ----------------------------------------
    @staticmethod
    def _init_same(problem, state):
        mmtx, data, X = problem.n_terms, problem.data, problem.X
        mu_old, Sigma_old = problem.mu_old, problem.Sigma_old
        null, num_old_terms = np.shape(mu_old)
        state.length_old = num_old_terms
        state.X_old = X  # all current columns belong to the previous model
        state.tausqd = 1 / problem.sigsqd0

        state.XotXo = np.asmatrix(np.transpose(state.X_old).dot(state.X_old))
        state.Xoty = np.transpose(state.X_old).dot(data)
        state.Sigma_old_inverse = np.linalg.inv(Sigma_old)
        state.astar = problem.a + len(data) / 2 + (mmtx + 1) / 2
        state.atau_star = problem.atau + (mmtx + 1) / 2
        state.yty = np.transpose(data).dot(data)
        state.ytXo = np.transpose(data).dot(state.X_old)
        state.mu_old = np.transpose(mu_old)

    def _step_same(self, problem, state):
        sigsqd, tausqd = state.sigsqd, state.tausqd
        Sigma_old_inverse, XotXo, Xoty, mu_old = state.Sigma_old_inverse, state.XotXo, state.Xoty, state.mu_old

        # Step 1: hold sigsqd and tausqd constant, draw betas
        Sigma_old_inverse_post = XotXo + (1 / tausqd) * Sigma_old_inverse
        Sigma_old_post = np.linalg.inv(Sigma_old_inverse_post)
        Lamb_old, Q_old = eigh(XotXo + (1 / tausqd) * Sigma_old_inverse)
        Lamb_tausqd_inv_old = 1 / Lamb_old
        mu_old_first_part = (Xoty + (1 / tausqd * Sigma_old_inverse).dot(mu_old))
        mu_old_post = Sigma_old_post.dot(mu_old_first_part)
        S_old = Q_old.dot((np.diag(Lamb_tausqd_inv_old) ** (1 / 2)))
        vec_old = np.random.normal(loc=0, scale=1, size=(state.length_old, 1))
        bo = np.transpose(mu_old_post + sigsqd ** (1 / 2) * (S_old).dot(vec_old))

        # Step 2: hold beta and tausqd constant, calculate sigsqd
        comp1 = 0.5 * (state.yty - state.ytXo.dot(bo.transpose()))
        comp2 = 0.5 * (-(bo).dot(Xoty) + (bo).dot(XotXo).dot(bo.transpose()))
        comp3 = 0.5 * (1 / tausqd) * ((bo).dot(Sigma_old_inverse).dot(bo.transpose()) -
                                      (bo).dot(Sigma_old_inverse).dot(mu_old))
        comp4 = 0.5 * (1 / tausqd) * (-np.transpose(mu_old).dot(Sigma_old_inverse).dot(bo.transpose()) +
                                      np.transpose(mu_old).dot(Sigma_old_inverse).dot(mu_old))
        bstar = comp1 + comp2 + comp3 + comp4 + problem.b
        sigsqd = math.nan if bstar < 0 else 1 / np.random.gamma(state.astar, 1 / bstar)

        # Step 3: hold beta and sigsqd constant, calculate tausqd
        comp1 = 0.5 * (1 / sigsqd) * ((bo).dot(Sigma_old_inverse).dot(bo.transpose()) -
                                      (bo).dot(Sigma_old_inverse).dot(mu_old))
        comp2 = 0.5 * (1 / sigsqd) * (-np.transpose(mu_old).dot(Sigma_old_inverse).dot(bo.transpose()) +
                                      np.transpose(mu_old).dot(Sigma_old_inverse).dot(mu_old))
        btau_star = comp1 + comp2 + problem.btau
        tausqd = 1 / np.random.gamma(state.atau_star, 1 / btau_star)

        # Step 4: log-likelihood of this draw (for the evidence)
        comp1 = -(state.n / 2) * np.log(sigsqd)
        comp2 = state.yty - state.ytXo.dot(bo.transpose())
        comp3 = -(bo).dot(Xoty) + (bo).dot(XotXo).dot(bo.transpose())
        lik = comp1 - 0.5 / sigsqd * (comp2 + comp3)

        state.sigsqd, state.tausqd = sigsqd, tausqd
        return state, Draw(beta=bo, sigsqd=sigsqd, tausqd=tausqd, lik=lik)

    # ---- case 3: new terms added to the previous model (warm prior on the old terms) ----------------------------
    @staticmethod
    def _init_expand(problem, state):
        mmtx, data, X = problem.n_terms, problem.data, problem.X
        mu_old, Sigma_old = problem.mu_old, problem.Sigma_old
        num_old_terms = np.shape(mu_old)[1]
        state.length_old = num_old_terms
        state.length_new = mmtx - num_old_terms + 1
        X_old = X[:, 0:state.length_old]
        X_new = X[:, state.length_old: state.length_old + state.length_new]
        state.X_old, state.X_new = X_old, X_new
        state.tausqd = 1 / problem.sigsqd0

        # Terms related to the old betas
        state.XotXo = np.asmatrix(np.transpose(X_old).dot(X_old))
        state.Xoty = np.transpose(X_old).dot(data)
        state.Sigma_old_inverse = np.linalg.inv(Sigma_old)
        state.Sigma_old_post = np.linalg.inv(state.XotXo + state.Sigma_old_inverse)
        Lamb_old, state.Q_old = eigh(state.XotXo + state.Sigma_old_inverse)
        state.Lamb_tausqd_inv_old = np.diag(np.linalg.inv((np.diag(Lamb_old))))

        # Terms related to the new betas
        state.XntXn = np.transpose(X_new).dot(X_new)
        state.Xnty = np.transpose(X_new).dot(data)
        state.XotXn = np.transpose(X_old).dot(X_new)
        state.XntXo = np.transpose(X_new).dot(X_old)
        state.Lamb_new, state.Q_new = eigh(state.XntXn)

        state.astar = problem.a + len(data) / 2 + (mmtx + 1) / 2
        state.atau_star = problem.atau + state.length_new / 2
        state.yty = np.transpose(data).dot(data)
        state.ytXo = np.transpose(data).dot(X_old)
        state.ytXn = np.transpose(data).dot(X_new)
        state.mu_old = np.transpose(mu_old)
        # previous draw of the new betas; zeros before the first draw (as the preallocated array had)
        state.betas_new_prev = np.asmatrix(np.zeros((1, state.length_new)))

    def _step_expand(self, problem, state):
        sigsqd, tausqd = state.sigsqd, state.tausqd
        Sigma_old_inverse, XotXo, Xoty, mu_old = state.Sigma_old_inverse, state.XotXo, state.Xoty, state.mu_old
        XotXn, XntXo, Xnty, XntXn = state.XotXn, state.XntXo, state.Xnty, state.XntXn
        yty, ytXo, ytXn = state.yty, state.ytXo, state.ytXn
        length_old, length_new = state.length_old, state.length_new

        # Step 1: hold betas_new, sigsqd, and tausqd constant. Draw betas_old
        mu_old_first_part = Xoty - XotXn.dot(state.betas_new_prev.transpose()) + Sigma_old_inverse.dot(mu_old)
        mu_old_post = state.Sigma_old_post.dot(mu_old_first_part)
        S_old = state.Q_old.dot((np.diag(state.Lamb_tausqd_inv_old) ** (1 / 2)))
        vec_old = np.random.normal(loc=0, scale=1, size=(length_old, 1))
        bo = np.transpose(mu_old_post + sigsqd ** (1 / 2) * (S_old).dot(vec_old))

        # Step 2: hold betas_old, sigsqd, and tausqd constant. Draw betas_new
        Lamb_tausqd_new = np.diag(state.Lamb_new) + (1 / tausqd) * np.identity(length_new)
        Lamb_tausqd_inv_new = np.diag(np.linalg.inv(Lamb_tausqd_new))
        mu_new_first_part = Xnty - XntXo.dot(bo.transpose())
        Sigma_new_inverse_post = XntXn + (1 / tausqd) * np.identity(length_new)
        mu_new_post = (np.linalg.inv(Sigma_new_inverse_post)).dot(mu_new_first_part)
        S_new = state.Q_new.dot((np.diag(Lamb_tausqd_inv_new) ** (1 / 2)))
        vec_new = np.random.normal(loc=0, scale=1, size=(length_new, 1))
        bn = np.transpose(mu_new_post + sigsqd ** (1 / 2) * (S_new).dot(vec_new))

        # Step 3: hold betas_old, betas_new, and tausqd constant. Draw sigsqd
        comp1 = 0.5 * (yty - ytXo.dot(bo.transpose()) - ytXn.dot(bn.transpose()))
        comp2 = 0.5 * (-(bo).dot(Xoty) + (bo).dot(XotXo).dot(bo.transpose()) +
                       (bo).dot(XotXn).dot(bn.transpose()))
        comp3 = 0.5 * (-(bn).dot(Xnty) + (bn).dot(XntXo).dot(bo.transpose()) +
                       (bn).dot(XntXn).dot(bn.transpose()))
        comp4 = 0.5 / tausqd * ((bn).dot(bn.transpose()))
        comp5 = 0.5 * ((bo).dot(Sigma_old_inverse).dot(bo.transpose()) -
                       (bo).dot(Sigma_old_inverse).dot(mu_old))
        comp6 = 0.5 * (-np.transpose(mu_old).dot(Sigma_old_inverse).dot(bo.transpose()) +
                       np.transpose(mu_old).dot(Sigma_old_inverse).dot(mu_old))
        bstar = comp1 + comp2 + comp3 + comp4 + comp5 + comp6 + problem.b
        sigsqd = math.nan if bstar < 0 else 1 / np.random.gamma(state.astar, 1 / bstar)

        # Step 4: hold betas_old, betas_new, and sigsqd constant. Draw tausqd
        btau_star = (1 / (2 * sigsqd)) * (bn.dot(bn.transpose())) + problem.btau
        tausqd = 1 / np.random.gamma(state.atau_star, 1 / btau_star)

        # Step 5: log-likelihood of this draw (for the evidence)
        comp1 = -(state.n / 2) * np.log(sigsqd)
        comp2 = yty - ytXo.dot(bo.transpose()) - ytXn.dot(bn.transpose())
        comp3 = -(bo).dot(Xoty) + (bo).dot(XotXo).dot(bo.transpose()) + (bo).dot(XotXn).dot(bn.transpose())
        comp4 = -(bn).dot(Xnty) + (bn).dot(XntXo).dot(bo.transpose()) + (bn).dot(XntXn).dot(bn.transpose())
        lik = comp1 - 0.5 / sigsqd * (comp2 + comp3 + comp4)

        state.betas_new_prev = bn
        state.sigsqd, state.tausqd = sigsqd, tausqd
        return state, Draw(beta=np.concatenate((bo, bn), axis=1), sigsqd=sigsqd, tausqd=tausqd, lik=lik)

    def fit_terms(self, model, inputs, data):
            """
            this version uses the 'Xin' mode of the gibbs sampler

            builds a single-output bss-anova emulator for a stationary dataset in an
            automated fashion

            function inputs:
            'sigsqd0' is the initial guess for the obs error variance

            'inputs' is the set of inputs normalized on [0,1]: matrix or numpy array
            with columns corresponding to inputs and rows the different experimental designs

            'data' are the output dataset used to build the function: column vector,
            with entries corresponding to rows of 'inputs'

            'relats' is a boolean matrix indicating which terms should be excluded
            from the model building; for instance if a certain main effect should be
            excluded relats will include a row with a 1 in the column for that input
            and zeros elsewhere; if a certain two way interaction should be excluded
            there should be a row with ones in those columns and zeros elsewhere
            to exclude no terms 'relats = np.array([[0]])'. An example of excluding
            the first input main effect and its interaction with the third input for
            a case with three total inputs is:'relats = np.array([[1,0,0],[1,0,1]])'

            'phis' are a data structure with the spline coefficients for the basis
            functions, built with 'spline_coefficient.txt' and 'splineconvert' or
            'spline_coefficient_500.txt' and 'splineconvert500' (the former provides
            25 basis functions: enough for most things -- while the latter provides
            500: definitely enough for anything)

            'a' and 'b' are the shape and scale parameters of the ig distribution for
            the observation error variance of the data. the observation error model is
            white noise choose the mode of the ig distribution to match the noise in
            the output dataset and the mean to broaden it some

            'atau' and 'btau' are the parameters of the ig distribution for the 'tau
            squared' parameter: the variance of the beta priors is iid normal mean
            zero with variance equal to sigma squared times tau squared. tau squared
            must be scaled in the prior such that the product of tau squared and sigma
            squared scales with the output dataset

            'tolerance' controls how hard the function builder tries to find a better
            model once adding terms starts to show diminishing returns. a good
            default is 3 -- large datasets could benefit from higher values

            'draws' is the total number of draws from the posterior for each tested
            model

            'draws' is the total number of draws from the posterior for each tested

            'gimmie' is a boolean causing the routine to return the most complex
            model tried instead of the model with the optimum bic

            'aic' is a boolean specifying the use of the aikaike information
            criterion

            function outputs:

            'betas' are a draw from the posterior distribution of coefficients: matrix,
            with rows corresponding to draws and columns corresponding to terms in the
            GP

            'mtx' is the basis function interaction matrix from the best model:
            matrix, with rows corresponding to terms in the GP (and thus to the
            columns of 'betas' and columns corresponding to inputs). A given entry in
            the matrix gives the order of the basis function appearing in a given term
            in the GP.
            All basis functions indicated on a given row are multiplied together.
            a zero indicates no basis function from a given input is present in a
            given term.

            'ev' is a vector of BIC values from all the models evaluated
            """
            phis = model.phis
            relats_in = model.relats_in
            a = model.a
            b = model.b
            atau = model.atau
            btau = model.btau
            tolerance = model.tolerance
            draws = model.burnin + model.draws  # after fitting, the 'burnin' draws will be discarded from 'betas'
            gimmie = model.gimmie
            way3 = model.way3
            aic = model.aic
            burn = model.burn # burn draws are disregarded prior to update fitting
            sigsqd0 = model.sigsqd0


            def modelBuilder():
                if model.built:
                    built_flag = True
                    mu_old = np.asmatrix(np.mean(model.betas[model.burn:-1], axis=0))
                    sigma_old = np.cov(model.betas[model.burn:-1].transpose())
                else:
                    built_flag = False
                    mu_old = []
                    sigma_old = []
                return built_flag, mu_old, sigma_old


            def perms(x):
                """Python equivalent of MATLAB perms."""
                # from https://stackoverflow.com/questions/38130008/python-equivalent-for-matlabs-perms
                a = np.vstack(list(itertools.permutations(x)))[::-1]

                return a

            def gibbs_Xin_update(sigsqd0, inputs, data, phis, Xin, discmtx, a, b, atau, btau, phind, xsm, mu_old,
                                 Sigma_old, draws):
                """
                Build the design matrix for the terms in 'discmtx' (extending 'Xin') and draw the betas under the warm
                prior 'mu_old', 'Sigma_old' (the previous model) with the 'gibbs_update' sampler. Returns betas, sigs,
                taus, X (trimmed) and ev.
                """
                X = model._design_matrix(inputs, Xin, discmtx, phind, xsm)
                problem = SamplingProblem(X=X, data=data, n_terms=model._n_terms(discmtx), draws=draws, a=a, b=b,
                                          atau=atau, btau=btau, sigsqd0=sigsqd0, tausqd0=None, mu_old=mu_old,
                                          Sigma_old=Sigma_old)
                result = self.sample(problem)
                return result.betas, result.sigs, result.taus, result.X, result.ev

            # Check if initial model of updated
            [built_flag, mu_old, sigma_old] = modelBuilder()

            # Prepare phind and xsm if using cubic splines, else match variable names required for gibbs argument
            if model.kernel == model.kernels[0]:  # == 'Cubic Splines':
                _, phind, xsm = model._inputs_to_phind(inputs)  # ..., phis=model.phis, kernel=model.kernel) already true
            elif model.kernel == model.kernels[1]:  # == 'Bernoulli Polynomials':
                phind = None
                xsm = inputs


            # 'n' is the number of datapoints whereas 'm' is the number of inputs
            n, m = np.shape(inputs)
            mrel = n
            damtx = []
            evs = []

            # Conversion of Lines 79-100 of emulator_Xin.m
            if np.logical_not(
                    all([isinstance(index, int) for index in relats_in])):  # checks relats to see if it's an array
                if sum(np.logical_not(relats_in)).all():
                    relats = np.zeros((sum(np.logical_not(relats_in)), m))
                    ind = 1
                    for i in range(0, m):
                        if np.logical_not(relats_in[i]):
                            relats[ind][i] = 1
                            ind = ind + 1
                    ind_in = m + 1
                    for i in range(0, m - 1):
                        for j in range(i + 1, m):
                            if np.logical_not(relats_in[ind_in]):
                                relats[ind][i] = 1
                                relats[ind][j] = 1
                                ind = ind + 1
                        ind_in = ind_in + 1
                mrel = sum(np.logical_not(relats_in)).all()
            else:
                mrel = sum(np.logical_not(relats_in))

            # Define the number of terms the interaction matrix needs
            if np.size(mu_old) == 0:
                num_old_terms = 0
            else:
                null, num_old_terms = np.shape(mu_old)

            # End conversion

            # 'ind' is an integer which controls the development of new terms
            ind = 1
            greater = 0
            finished = 0
            X = []

            while True:
                # first we have to come up with all combinations of 'm' integers that
                # sums up to ind (by twos since we only do two-way interactions)
                if ind == 1:
                    i_list = [0]
                else:
                    i_list = np.arange(0, math.floor(ind / 2) + 0.1, 1)
                    i_list = i_list[::-1]
                    # adding 0.1 to correct index list generation using floor function

                for i in i_list:

                    if m > 1:
                        vecs = np.zeros(m)
                        vecs[0] = ind - i
                        vecs[1] = i
                        vecs = np.unique(perms(vecs), axis=0)

                        killrow = []
                        for t in range(mrel):
                            for iter in range(vecs.shape[0]):
                                if np.array_equal(relats_in[t, :].ravel().nonzero(), vecs[iter, :].ravel().nonzero()):
                                    killrow.append(iter)
                        vecs = np.delete(vecs, killrow, 0)

                    else:
                        vecs = ind

                    if np.size(damtx) == 0:
                        damtx = vecs
                    else:
                        if np.shape(damtx) == () or np.shape(vecs) == ():  # part of fix for single input model
                            if np.shape(damtx) == ():
                                damtx = np.array([damtx, vecs])
                                damtx = np.reshape(damtx, [len(damtx), 1])
                            else:
                                damtx = np.append(damtx, vecs)
                                damtx = np.reshape(damtx, [len(damtx), 1])
                        else:
                            damtx = np.concatenate((damtx, vecs), axis=0)

                    interaction_matrix_length, null = np.shape(damtx)

                    if num_old_terms - 1 <= interaction_matrix_length:  # Make sure number of terms is appropriate

                        betas, sigs, null, X, ev \
                            = gibbs_Xin_update(sigsqd0, inputs, data, phis, X, damtx, a, b, atau \
                                               , btau, phind, xsm, mu_old, sigma_old, draws=draws)

                        # Boolean implementation of the AIC if passed as 'True'
                        if aic:
                            if np.shape(damtx) == ():  # for single input models
                                dam = 1
                            else:
                                dam, null = np.shape(damtx)

                            ev = ev + (2 - np.log(n)) * dam

                        print(ind,ev)

                        # Keep running list of the evidence values for the sampling
                        if np.size(evs) == 0:
                            evs = [ev]
                        else:
                            evs = np.concatenate((evs, [ev]))

                        # ev (evidence) is the BIC and the smaller the better

                        if ev == np.min(evs):
                            betas_best = betas
                            sigs_best = sigs
                            mtx = damtx
                            greater = 1

                        elif greater <= tolerance:
                            greater = greater + 1

                        else:
                            finished = 1
                            model.built = True
                            break

                        if m == 1:
                            break
                if finished != 0:
                    break

                ind = ind + 1

                if ind > len(phis):
                    break

            # Implementation of 'gimme' feature
            if gimmie:
                betas_best = betas
                sigs_best = sigs
                mtx = damtx

            return betas_best, sigs_best, mtx, evs
