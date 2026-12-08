"""Tests for FoKLSpec and the spec-level behaviour of jax_evaluate: normalization, clipping, link, save/load."""
import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from FoKL import FoKLRoutines
from FoKL.spec import FoKLSpec, spec_from_model
from FoKL.evaluate_jax import jax_evaluate


def _fitted(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(2, 5, (80, 2))  # physical units, away from [0, 1]
    y = 1 + 2 * (x[:, 0] - 2) / 3 - (x[:, 1] - 2) / 3 + rng.normal(0, 0.05, 80)
    model = FoKLRoutines.FoKL(burnin=40, draws=60, UserWarnings=False, ConsoleOutput=False)
    np.random.seed(seed)
    model.fit(x, y, clean=True)
    return model, x


def _physical(model, normalized_inputs):
    lo = np.array([b[0] for b in model.minmax])
    span = np.array([b[1] - b[0] for b in model.minmax])
    return lo + normalized_inputs * span


def test_physical_inputs_match_normalized_inputs():
    model, _ = _fitted()
    jf = jax_evaluate(model)
    b = model.betas[30]
    via_normalized = np.asarray(jf(np.asarray(model.inputs), b, normalized=True))
    via_physical = np.asarray(jf(_physical(model, np.asarray(model.inputs)), b))
    assert np.allclose(via_normalized, via_physical, rtol=0, atol=1e-12)


def test_clip_limits_inputs_to_the_bounds():
    model, _ = _fitted()
    spec = spec_from_model(model, clip=True)
    jf = jax_evaluate(spec)
    b = model.betas[30]
    outside = _physical(model, np.array([[-0.5, 1.5], [0.3, 2.0]]))  # outside the bounds
    clipped = np.clip(np.array([[-0.5, 1.5], [0.3, 2.0]]), 0.0, 1.0)
    assert np.allclose(np.asarray(jf(outside, b)), np.asarray(jax_evaluate(model)(clipped, b, normalized=True)))


def test_exp_link_is_exp_of_the_linear_expansion():
    model, _ = _fitted()
    lin = jax_evaluate(spec_from_model(model, link='identity'))
    expo = jax_evaluate(spec_from_model(model, link='exp'))
    x = _physical(model, np.asarray(model.inputs))
    b = model.betas[20:30]
    assert np.allclose(np.asarray(expo(x, b)), np.exp(np.asarray(lin(x, b))), rtol=1e-12)


def test_spec_built_by_hand_matches_the_model_it_describes():
    model, _ = _fitted()
    spec = FoKLSpec(kernel=model.kernel, mtx=np.asarray(model.mtx).tolist(), bounds=model.minmax)
    x = _physical(model, np.asarray(model.inputs))
    b = model.betas[20:40]
    assert np.allclose(np.asarray(jax_evaluate(spec)(x, b)), np.asarray(jax_evaluate(model)(x, b)), rtol=0, atol=1e-12)


def test_spec_save_and_load_round_trip(tmp_path):
    model, _ = _fitted()
    spec = spec_from_model(model, link='exp', clip=True)
    path = tmp_path / "gp.json"
    spec.save(path)
    loaded = FoKLSpec.load(path)
    assert loaded == spec


def test_spec_rejects_bad_input():
    with pytest.raises(ValueError, match="Kernel"):
        FoKLSpec(kernel="nope", mtx=[[1]], bounds=[[0, 1]])
    with pytest.raises(ValueError, match="Link"):
        FoKLSpec(kernel="Cubic Splines", mtx=[[1]], bounds=[[0, 1]], link="log")
    with pytest.raises(ValueError, match="max > min"):
        FoKLSpec(kernel="Cubic Splines", mtx=[[1]], bounds=[[1, 0]])
    with pytest.raises(ValueError, match="column per input"):
        FoKLSpec(kernel="Cubic Splines", mtx=[[1, 0]], bounds=[[0, 1]])


def test_evaluator_works_inside_an_outer_jit_and_grad():
    model, _ = _fitted()
    jf = jax_evaluate(spec_from_model(model, link='exp', clip=True))
    x = jnp.asarray(_physical(model, np.asarray(model.inputs)))

    @jax.jit
    def loss(b):
        return jnp.sum(jf(x, b))

    b0 = jnp.asarray(model.betas[30])
    g = jax.grad(loss)(b0)
    assert np.all(np.isfinite(np.asarray(g)))
    assert np.isclose(float(loss(b0)), float(jnp.sum(jf(x, b0))))
