"""
Pure JAX evaluation of a FoKL model. Built from the 'vmap' maps in 'JAX_Eval.evaluate_jax', with the model state removed.

    phis  = pack_phis(kernel, model.phis, model.kernels)      # coefficients as one array (once per model)
    modells = predict(kernel, phis, mtx, normputs, betas)     # (n, M): one column per row of 'betas'

Every argument is passed in, nothing is read from or cached on a model, so 'predict' is a pure function. 'mtx' is a
runtime integer array, so changing the structure does not recompile. The kernel is a static argument (one compile per
kernel). 'normputs' are already normalized inputs; draw selection (which rows of 'betas') is up to the caller.

Requires JAX. Only this module imports JAX, so FoKL itself does not require it.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

CUBIC = 'Cubic Splines'
BERNOULLI = 'Bernoulli Polynomials'
KERNELS = (CUBIC, BERNOULLI)
SEGMENTS = 499  # number of cubic segments on [0, 1] in the spline coefficients


def pack_phis(kernel, phis, kernels):
    """Coefficients as one array: (n_basis, 4, 499) for cubic splines, (n_basis, max_degree+1) for Bernoulli."""
    if kernel == kernels[0]:
        return jnp.asarray(np.stack([np.asarray(p[:4], dtype=float) for p in phis]))
    if kernel == kernels[1]:
        coeffs = [np.asarray(p, dtype=float).reshape(-1) for p in phis]
        width = max(len(c) for c in coeffs)
        return jnp.asarray(np.stack([np.pad(c, (0, width - len(c))) for c in coeffs]))  # zero padding adds nothing
    raise ValueError(f"Kernel {kernel!r} is not supported by the JAX evaluator. Use one of {list(kernels)}.")


def _cubic_basis(phis, normputs, mtx):
    """(n, n_terms): product over dimensions of the cubic-spline basis, one column per term of 'mtx'."""
    phind = jnp.ceil(normputs * SEGMENTS)
    phind = phind + (phind == 0)  # 0 is moved to segment 1, as in FoKL._inputs_to_phind
    spacing = 1 / SEGMENTS
    X = (normputs - (phind - 1) * spacing) / spacing  # local coordinate within the segment
    phind = phind.astype(jnp.int32) - 1
    X_sc = jnp.stack([X ** a for a in (1, 2, 3)], axis=2)  # (n, n_dims, 3)

    def cubic_func(phis, phind, X, num):
        return jnp.where(num > 0,
                         phis[num - 1][0][phind] + phis[num - 1][1][phind] * X[0]
                         + phis[num - 1][2][phind] * X[1] + phis[num - 1][3][phind] * X[2],
                         1.0)

    map_dims = jax.vmap(cubic_func, in_axes=(None, 0, 0, 0))           # over dimensions
    map_terms = jax.vmap(map_dims, in_axes=(None, None, None, 0))      # over terms (rows of mtx)
    map_rows = jax.vmap(map_terms, in_axes=(None, 0, 0, None))         # over inputs (rows of normputs)
    return jnp.prod(map_rows(phis, phind, X_sc, mtx), axis=2)


def _bernoulli_basis(phis, normputs, mtx):
    """(n, n_terms): product over dimensions of the Bernoulli basis, one column per term of 'mtx'."""

    def bernoulli_func(phis, num, x):
        coeff = phis[num - 1]
        result = jnp.where(x > 0.5, ((-1) ** num) * jnp.polyval(coeff[::-1], 1 - x), jnp.polyval(coeff[::-1], x))
        return jnp.where(num > 0, result, 1.0)

    map_dims = jax.vmap(bernoulli_func, in_axes=(None, 0, 0))          # over dimensions
    map_terms = jax.vmap(map_dims, in_axes=(None, 0, None))            # over terms
    map_rows = jax.vmap(map_terms, in_axes=(None, None, 0))            # over inputs
    return jnp.prod(map_rows(phis, mtx, normputs), axis=2)


@partial(jax.jit, static_argnames=('kernel',))
def predict(kernel, phis, mtx, normputs, betas):
    """Pure: the model at normalized inputs 'normputs' for each row of 'betas'. Returns (n, M)."""
    normputs = jnp.asarray(normputs)
    if normputs.ndim == 1:
        normputs = normputs[:, jnp.newaxis]
    mtx = jnp.asarray(mtx, dtype=jnp.int32)
    betas = jnp.asarray(betas)
    if betas.ndim == 1:
        betas = betas[jnp.newaxis, :]
    if kernel == CUBIC:
        B = _cubic_basis(phis, normputs, mtx)
    elif kernel == BERNOULLI:
        B = _bernoulli_basis(phis, normputs, mtx)
    else:
        raise ValueError(f"Kernel {kernel!r} is not supported by the JAX evaluator.")
    X = jnp.concatenate([jnp.ones((normputs.shape[0], 1)), B], axis=1)  # intercept first
    return X @ betas.T


def jax_evaluate(source):
    """
    Build the JAX evaluator from a FoKLSpec or a fitted FoKL model:  jf = jax_evaluate(source), then

        jf(inputs, params, mtx=None, normalized=False)

    inputs     : (n, n_inputs). Physical inputs by default: they are normalized with the spec's bounds and clipped if
                 'clip'. Pass normalized=True if the inputs are already in [0, 1] (e.g., model.inputs).
    params     : one beta vector (n_terms+1,) -> (n,); or draws (M, n_terms+1) -> (n, M).
    mtx        : interaction matrix; defaults to the spec's (or the model's). An argument, not a constant, so a
                 different mtx with the same shape does not recompile.
    The spec's link ('identity' or 'exp') is applied to the linear expansion.

    The kernel, basis coefficients, bounds and link are read once, here. jf reads nothing from its source, so it is a
    pure function of its arguments and can be jitted, differentiated and vmapped inside another JAX computation.
    """
    from FoKL.spec import FoKLSpec, spec_from_model
    if isinstance(source, FoKLSpec):
        spec = source
        phis = getKernels_phis(spec.kernel)
    else:  # a fitted model: its own coefficients (an advanced user may have supplied others)
        spec = spec_from_model(source)
        phis = source.phis
    kernel = spec.kernel
    packed = pack_phis(kernel, phis, KERNELS)
    default_mtx = np.atleast_2d(np.asarray(spec.mtx, dtype=np.int32))
    lo = jnp.asarray([b[0] for b in spec.bounds])
    span = jnp.asarray([b[1] - b[0] for b in spec.bounds])
    clip = spec.clip
    link = spec.link

    def jf(inputs, params, mtx=None, normalized=False):
        x = jnp.asarray(inputs)
        if x.ndim == 1:
            x = x[:, jnp.newaxis]
        if not normalized:
            x = (x - lo) / span
            if clip:
                x = jnp.clip(x, 0.0, 1.0)
        mtx_ = default_mtx if mtx is None else np.atleast_2d(np.asarray(mtx, dtype=np.int32))
        params = jnp.asarray(params)
        out = predict(kernel, packed, mtx_, x, params)  # (n, M); a single beta is treated as M = 1
        if link == 'exp':
            out = jnp.exp(out)
        return out[:, 0] if params.ndim == 1 else out

    return jf


def getKernels_phis(kernel):
    """Default basis coefficients for a kernel, from FoKL's kernel files."""
    from FoKL import getKernels
    if kernel == CUBIC:
        return getKernels.sp500()
    if kernel == BERNOULLI:
        return getKernels.bernoulli()
    raise ValueError(f"Kernel {kernel!r} is not supported by the JAX evaluator.")
