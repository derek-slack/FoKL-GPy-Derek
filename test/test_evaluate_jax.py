"""Tests for the pure JAX evaluator ('jax_evaluate(model)'): agreement with NumPy, gradients, and a one-input model."""
import jax
jax.config.update("jax_enable_x64", True)  # compare in float64

import jax.numpy as jnp
import numpy as np
import pytest

from FoKL import FoKLRoutines
from FoKL.evaluate_jax import jax_evaluate


def _fitted(kernel="Cubic Splines", n_inputs=2, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, (80, n_inputs))
    y = 1 + 2 * x[:, 0] - (x[:, -1] if n_inputs > 1 else 0) + rng.normal(0, 0.05, 80)
    model = FoKLRoutines.FoKL(kernel=kernel, burnin=40, draws=60, UserWarnings=False, ConsoleOutput=False)
    np.random.seed(seed)
    model.fit(x if n_inputs > 1 else x[:, 0], y, clean=True)
    return model


@pytest.mark.parametrize("kernel", ["Cubic Splines", "Bernoulli Polynomials"])
def test_jax_matches_numpy_evaluate_for_each_kernel(kernel):
    model = _fitted(kernel)
    idx = np.arange(20, 60)
    X = model.design_matrix(model.prepare_inputs(None))
    reference = model.evaluate_draws(X, model.betas, idx)
    got = np.asarray(jax_evaluate(model)(np.asarray(model.inputs), model.betas[idx], normalized=True))
    assert got.shape == reference.shape
    assert np.allclose(got, reference, rtol=0, atol=1e-12)


def test_jax_handles_a_single_input_model():
    model = _fitted(n_inputs=1)
    idx = np.arange(20, 40)
    X = model.design_matrix(model.prepare_inputs(None))
    reference = model.evaluate_draws(X, model.betas, idx)
    got = np.asarray(jax_evaluate(model)(np.asarray(model.inputs), model.betas[idx], normalized=True))
    assert np.allclose(got, reference, rtol=0, atol=1e-12)


def test_jax_evaluator_is_pure_and_repeatable():
    model = _fitted()
    f = jax_evaluate(model)
    x = np.asarray(model.inputs)
    b = model.betas[20:40]
    first = np.asarray(f(x, b, normalized=True))
    second = np.asarray(f(x, b, normalized=True))
    assert np.array_equal(first, second)
    # changing the model afterwards does not change an evaluator already built
    model.betas = model.betas * 0.0
    assert np.array_equal(np.asarray(f(x, b, normalized=True)), first)


@pytest.mark.parametrize("kernel", ["Cubic Splines", "Bernoulli Polynomials"])
def test_gradient_with_respect_to_betas_matches_finite_differences(kernel):
    model = _fitted(kernel)
    f = jax_evaluate(model)
    x = jnp.asarray(model.inputs)
    beta0 = jnp.asarray(model.betas[30])

    def loss(b):
        # a scalar function of a single draw's coefficients: the sum of predictions
        return jnp.sum(f(x, b, normalized=True))

    grad = np.asarray(jax.grad(loss)(beta0))
    eps = 1e-6
    fd = np.zeros_like(grad)
    for i in range(beta0.size):
        step = np.zeros(beta0.size)
        step[i] = eps
        fd[i] = (float(loss(beta0 + step)) - float(loss(beta0 - step))) / (2 * eps)
    assert np.allclose(grad, fd, rtol=1e-5, atol=1e-7)


def test_unsupported_kernel_raises():
    from FoKL.evaluate_jax import pack_phis
    with pytest.raises(ValueError, match="not supported"):
        pack_phis("Not A Kernel", [], ["Cubic Splines", "Bernoulli Polynomials"])


def test_structure_is_an_argument_not_a_constant():
    # 'predict' takes 'mtx' at run time, so a second structure gives the NumPy answer without rebuilding anything
    from FoKL.evaluate_jax import pack_phis, predict
    model = _fitted()
    phis = pack_phis(model.kernel, model.phis, model.kernels)
    other = np.array([[2, 0], [0, 2]])
    model.mtx = other
    X = model.design_matrix(model.prepare_inputs(None), mtx=other)
    reference = model.evaluate_draws(X, model.betas, np.arange(20, 40))
    got = np.asarray(predict(model.kernel, phis, other, np.asarray(model.inputs), model.betas[20:40]))
    assert np.allclose(got, reference, rtol=0, atol=1e-12)


def test_single_beta_returns_one_column():
    model = _fitted()
    jf = jax_evaluate(model)
    x = np.asarray(model.inputs)
    one = np.asarray(jf(x, model.betas[30], normalized=True))
    many = np.asarray(jf(x, model.betas[[30]], normalized=True))
    assert one.shape == (x.shape[0],)
    assert np.allclose(one, many[:, 0], rtol=0, atol=1e-14)


def test_changing_mtx_values_does_not_recompile():
    from FoKL.evaluate_jax import predict
    model = _fitted()
    jf = jax_evaluate(model)
    x = np.asarray(model.inputs)
    jf(x, model.betas[20:30], normalized=True)
    before = predict._cache_size()
    other = np.array([[2, 0], [0, 2]])
    got = np.asarray(jf(x, model.betas[20:30], mtx=other, normalized=True))
    assert predict._cache_size() == before  # same shapes, new values: no new compile
    model.mtx = other
    X = model.design_matrix(model.prepare_inputs(None), mtx=other)
    assert np.allclose(got, model.evaluate_draws(X, model.betas, np.arange(20, 30)), rtol=0, atol=1e-12)
