"""Tests for cost functions and 'FoKL.score'. Uses synthetic data so it runs without the CSV files in this folder."""
import numpy as np
import pytest

from FoKL import FoKLRoutines
from FoKL.cost_functions import CostFunction, get_cost, register_cost, RMSE, Coverage


def _fitted(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, (80, 2))
    y = 1 + 2 * x[:, 0] - x[:, 1] + rng.normal(0, 0.05, 80)
    model = FoKLRoutines.FoKL(burnin=40, draws=60, UserWarnings=False, ConsoleOutput=False)
    np.random.seed(seed)
    model.fit(x, y, clean=True)
    return model


def test_rmse_matches_the_formula():
    mean = np.array([1.0, 2.0, 4.0])
    data = np.array([[1.5], [2.0], [3.0]])
    expected = np.sqrt(np.mean((mean - data.ravel()) ** 2))
    assert np.isclose(RMSE()(mean, data), expected)


def test_coverage_is_the_fraction_inside_the_bounds():
    mean = np.zeros(4)
    bounds = np.array([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=float)
    data = np.array([0.5, 1.5, -0.1, 1.0])  # inside, outside, outside, inside (bounds inclusive)
    assert np.isclose(Coverage()(mean, data, bounds), 0.5)


def test_coverage_requires_bounds():
    with pytest.raises(ValueError, match="bounds"):
        Coverage()(np.zeros(3), np.zeros(3))


def test_score_uses_bounds_only_when_the_cost_needs_them():
    model = _fitted()
    mean = model.evaluate(model.inputs)
    assert np.isclose(model.score("rmse"), RMSE()(mean, model.data))
    _, bounds = model.evaluate(model.inputs, ReturnBounds=True)
    assert np.isclose(model.score("coverage"), Coverage()(mean, model.data, bounds))


def test_rmse_method_is_the_rmse_score():
    model = _fitted()
    assert np.isclose(model.rmse(), model.score("rmse"))
    assert model.score("rmse", data=False) is None


def test_unknown_cost_name_raises():
    with pytest.raises(ValueError, match="Unknown cost function"):
        get_cost("not_a_cost")


def test_user_defined_cost_can_be_registered_and_used():
    @register_cost
    class MaxAbsError(CostFunction):
        name = "max_abs_error"

        def __call__(self, mean, data, bounds=None, **kwargs):
            return float(np.max(np.abs(np.ravel(mean) - np.ravel(data))))

    model = _fitted()
    mean = model.evaluate(model.inputs)
    assert np.isclose(model.score("max_abs_error"), np.max(np.abs(mean - np.ravel(model.data))))


def test_nll_matches_the_gaussian_likelihood_of_each_draw():
    model = _fitted()
    idx = np.arange(10, 40)
    value = model.score("nll", draw_idx=idx)
    modells = model.evaluate_draws(model.design_matrix(model.prepare_inputs(None)), model.betas, idx)
    y = np.ravel(model.data)
    n = y.size
    per_draw = []
    for i, s in zip(idx, np.ravel(model.sigs)[idx]):
        resid = y - modells[:, list(idx).index(i)]
        per_draw.append(0.5 * n * np.log(2 * np.pi * s) + np.sum(resid ** 2) / (2 * s))
    assert np.isclose(value, np.mean(per_draw))


def test_nll_is_finite_and_lower_for_a_better_fit():
    model = _fitted()
    good = model.score("nll")
    assert np.isfinite(good)
    # a model whose mean is shifted far from the data is less likely, so its nll is larger
    model.betas = model.betas.copy()
    model.betas[:, 0] += 10.0
    assert model.score("nll") > good


def test_nll_needs_the_models_own_draws():
    model = _fitted()
    with pytest.raises(ValueError, match="sigsqd"):
        model.score("nll", betas=model.betas)
