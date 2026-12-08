"""
FoKL model specification: the kernel, structure, normalization and link of a model, as plain data.

A spec does not need a fitted model. 'FoKLSpec' can be built by hand, from a fitted model ('spec_from_model'), saved to
and loaded from JSON. 'FoKL.evaluate_jax.jax_evaluate' builds the evaluator from either a spec or a model.

    spec = FoKLSpec(kernel='Cubic Splines', mtx=[[1, 0], [0, 1]], bounds=[[0, 10], [0, 1]], clip=True, link='exp')

No JAX here, so the spec can be used without it.
"""
import json
from dataclasses import dataclass

import numpy as np

KERNELS = ('Cubic Splines', 'Bernoulli Polynomials')
LINKS = ('identity', 'exp')


@dataclass
class FoKLSpec:
    """
    kernel : 'Cubic Splines' or 'Bernoulli Polynomials'.
    mtx    : interaction matrix, one row per term and one column per input; 0 means no basis in that input.
    bounds : [min, max] per input, used to normalize physical inputs to [0, 1].
    clip   : True to clip normalized inputs to [0, 1] before the basis is evaluated. Bernoulli polynomials grow quickly
             outside [0, 1], so clipping is advisable with the 'exp' link.
    link   : 'identity' (prediction = linear expansion) or 'exp' (prediction = exp(linear expansion)).
    """
    kernel: str
    mtx: list
    bounds: list
    clip: bool = False
    link: str = 'identity'

    def __post_init__(self):
        if self.kernel not in KERNELS:
            raise ValueError(f"Kernel {self.kernel!r} is not supported. Use one of {list(KERNELS)}.")
        if self.link not in LINKS:
            raise ValueError(f"Link {self.link!r} is not supported. Use one of {list(LINKS)}.")
        if not isinstance(self.clip, bool):
            raise ValueError("'clip' must be True or False.")
        bounds = np.asarray(self.bounds, dtype=float)
        if bounds.ndim != 2 or bounds.shape[1] != 2 or bounds.shape[0] < 1:
            raise ValueError("'bounds' must be a list of [min, max] pairs, one per input.")
        if np.any(bounds[:, 1] <= bounds[:, 0]):
            raise ValueError("Each [min, max] in 'bounds' must have max > min.")
        mtx = np.atleast_2d(np.asarray(self.mtx))
        if mtx.ndim != 2 or mtx.shape[1] != bounds.shape[0]:
            raise ValueError(f"'mtx' must have one column per input ({bounds.shape[0]}), got shape {mtx.shape}.")
        if not np.all(mtx == np.round(mtx)) or np.any(mtx < 0):
            raise ValueError("'mtx' must contain non-negative integers.")
        self.mtx = mtx.astype(int).tolist()
        self.bounds = bounds.tolist()

    @property
    def n_inputs(self):
        return len(self.bounds)

    @property
    def n_terms(self):
        return len(self.mtx)

    @property
    def n_params(self):
        """Length of one beta vector: intercept plus one per term."""
        return self.n_terms + 1

    def to_dict(self):
        return {'kernel': self.kernel, 'mtx': self.mtx, 'bounds': self.bounds, 'clip': self.clip, 'link': self.link}

    @classmethod
    def from_dict(cls, d):
        return cls(kernel=d['kernel'], mtx=d['mtx'], bounds=d['bounds'], clip=d.get('clip', False),
                   link=d.get('link', 'identity'))

    def save(self, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filename):
        with open(filename, 'r', encoding='utf-8') as f:
            return cls.from_dict(json.load(f))


def spec_from_model(model, link='identity', clip=False):
    """The spec of a fitted FoKL model: its kernel, 'mtx' and normalization bounds ('model.minmax')."""
    bounds = [list(b) for b in model.minmax]
    return FoKLSpec(kernel=model.kernel, mtx=np.atleast_2d(np.asarray(model.mtx)).tolist(), bounds=bounds,
                    clip=clip, link=link)
