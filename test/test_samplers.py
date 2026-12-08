"""Tests for the shared sampler director and the 'sampler' / 'sampler_options' hyperparameters.

Uses synthetic data so it runs without the CSV files in this folder.
"""
import numpy as np
import pytest

from FoKL import FoKLRoutines
from FoKL.samplers import GibbsSampler, HMCSampler, SamplingProblem, get_sampler, SAMPLERS


def _design(seed=0, n=60):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, (n, 2))
    X = np.column_stack([np.ones(n), x[:, 0], x[:, 1], x[:, 0] * x[:, 1]])
    y = (1 + 2 * x[:, 0] - x[:, 1] + 0.5 * x[:, 0] * x[:, 1] + rng.normal(0, 0.1, n)).reshape(-1, 1)
    return X, y


def _problem(X, y, draws):
    return SamplingProblem(X=X, data=y, n_terms=X.shape[1] - 1, draws=draws, a=4, b=0.05, atau=4, btau=0.5,
                           sigsqd0=0.05 / 5, tausqd0=0.5 / 5)


def _synthetic_inputs(seed=0, n=80):
    rng = np.random.default_rng(seed)
    inputs = rng.uniform(0, 1, (n, 2))
    data = 1 + 2 * inputs[:, 0] - inputs[:, 1] + rng.normal(0, 0.05, n)
    return inputs, data


def test_registry_lists_all_samplers():
    assert {"gibbs", "gibbs_update", "hmc"} <= set(SAMPLERS)


def test_unknown_sampler_name_raises():
    with pytest.raises(ValueError, match="Unknown sampler"):
        FoKLRoutines.FoKL(sampler="nuts")


def test_unexpected_sampler_option_raises():
    with pytest.raises(ValueError, match="Unexpected option"):
        FoKLRoutines.FoKL(sampler="gibbs", sampler_options={"step_size": 0.1})
    with pytest.raises(ValueError, match="Unexpected option"):
        get_sampler("hmc", {"not_an_option": 1})


def test_hmc_option_validation():
    with pytest.raises(ValueError, match="step_size"):
        HMCSampler(step_size=2.5)
    with pytest.raises(ValueError, match="leapfrog_steps"):
        HMCSampler(leapfrog_steps=0)


def test_update_flag_needs_gibbs_update_compatible_sampler():
    with pytest.raises(ValueError, match="gibbs_update"):
        FoKLRoutines.FoKL(update=True, sampler="hmc")


def test_sampler_settings_survive_clear():
    model = FoKLRoutines.FoKL(sampler="hmc", sampler_options={"step_size": 0.3})
    model.clear()
    assert model.sampler == "hmc"
    assert model.sampler_options == {"step_size": 0.3}


def test_hmc_and_gibbs_target_the_same_posterior():
    X, y = _design()
    np.random.seed(1)
    gibbs = GibbsSampler().sample(_problem(X, y, 8000))
    np.random.seed(2)
    hmc = HMCSampler().sample(_problem(X, y, 8000))

    burn = 1000
    g_mean, g_sd = gibbs.betas[burn:].mean(axis=0), gibbs.betas[burn:].std(axis=0)
    h_mean = hmc.betas[burn:].mean(axis=0)
    # Monte Carlo error is far below a quarter of the posterior standard deviation with these draws
    assert np.all(np.abs(g_mean - h_mean) < 0.25 * g_sd)
    assert np.isclose(gibbs.ev, hmc.ev)  # evidence depends only on the least-squares fit


def test_hmc_acceptance_is_reported_and_reasonable():
    X, y = _design()
    sampler = HMCSampler()
    np.random.seed(3)
    sampler.sample(_problem(X, y, 500))
    assert 0.3 < sampler.acceptance_rate <= 1.0


def test_fit_runs_with_hmc():
    inputs, data = _synthetic_inputs()
    np.random.seed(4)
    model = FoKLRoutines.FoKL(sampler="hmc", sampler_options={"leapfrog_steps": 5}, burnin=50, draws=100,
                              UserWarnings=False, ConsoleOutput=False)
    betas, mtx, evs = model.fit(inputs, data, clean=True)
    assert betas.shape[0] == 100
    assert np.all(np.isfinite(betas))


def test_gibbs_update_sampler_matches_update_flag():
    inputs, data = _synthetic_inputs()
    kwargs = dict(burnin=50, draws=100, UserWarnings=False, ConsoleOutput=False)

    np.random.seed(5)
    via_flag = FoKLRoutines.FoKL(update=True, **kwargs)
    b1, m1, e1 = via_flag.fit(inputs, data, clean=True)

    np.random.seed(5)
    via_name = FoKLRoutines.FoKL(sampler="gibbs_update", **kwargs)
    b2, m2, e2 = via_name.fit(inputs, data, clean=True)

    assert np.array_equal(np.asarray(b1, dtype=float), np.asarray(b2, dtype=float))
    assert np.array_equal(np.asarray(e1, dtype=float), np.asarray(e2, dtype=float))


def test_fit_keyword_sets_hyperparameter_and_rejects_unknown_keyword():
    inputs, data = _synthetic_inputs()
    model = FoKLRoutines.FoKL(burnin=30, draws=40, UserWarnings=False, ConsoleOutput=False)
    model.fit(inputs, data, clean=True, sampler="hmc", sampler_options={"step_size": 0.4})
    assert model.sampler == "hmc"
    assert model.sampler_options == {"step_size": 0.4}
    with pytest.raises(ValueError, match="Unexpected keyword"):
        model.fit(inputs, data, clean=True, not_a_keyword=1)


def test_sampler_downselect_capability_flags():
    from FoKL.samplers import GibbsUpdateSampler
    assert GibbsSampler.supports_downselect is True
    assert HMCSampler.supports_downselect is True
    assert GibbsUpdateSampler.supports_downselect is False


def test_downselect_false_only_adds_terms(monkeypatch):
    # With removal off, the candidate term matrix can only grow. Removal would shrink it.
    inputs, data = _synthetic_inputs()
    model = FoKLRoutines.FoKL(burnin=20, draws=30, UserWarnings=False, ConsoleOutput=False, downselect=False)
    rows_seen = []
    original = model._sample_terms

    def spy(inputs_, data_, Xin, discmtx, *args, **kwargs):
        rows_seen.append(FoKLRoutines.FoKL._n_terms(discmtx))
        return original(inputs_, data_, Xin, discmtx, *args, **kwargs)

    monkeypatch.setattr(model, "_sample_terms", spy)
    np.random.seed(6)
    model.fit(inputs, data, clean=True)
    assert len(rows_seen) > 0
    assert all(later >= earlier for earlier, later in zip(rows_seen, rows_seen[1:]))


def test_downselect_string_is_converted_to_bool():
    model = FoKLRoutines.FoKL(downselect="off")
    assert model.downselect is False
