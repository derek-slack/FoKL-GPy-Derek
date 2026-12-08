"""
Samplers for the FoKL beta coefficients.

Choose a sampler with the 'sampler' hyperparameter and tune it with 'sampler_options':

    model = FoKL(sampler='gibbs')                                   # default
    model = FoKL(sampler='hmc', sampler_options={'step_size': 0.5, 'leapfrog_steps': 10})
    model = FoKL(sampler='gibbs_update', update=True)               # updating a previously built model

Every sampler runs through the same director, 'Sampler.sample'. See 'base.py' for the call structure.
"""
from FoKL.samplers.base import Draw, SampleResult, Sampler, SamplingProblem
from FoKL.samplers.registry import SAMPLERS, get_sampler, register_sampler
from FoKL.samplers.gibbs import GibbsSampler
from FoKL.samplers.gibbs_update import GibbsUpdateSampler
from FoKL.samplers.hmc import HMCSampler

__all__ = [
    "Sampler", "SamplingProblem", "SampleResult", "Draw",
    "GibbsSampler", "GibbsUpdateSampler", "HMCSampler",
    "SAMPLERS", "get_sampler", "register_sampler",
]
