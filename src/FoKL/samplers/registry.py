"""Registry that maps the user-facing 'sampler' option to a sampler class."""
from FoKL.samplers.base import Sampler

SAMPLERS = {}


def register_sampler(cls):
    """Class decorator: make a 'Sampler' subclass available by its 'name'."""
    if not (isinstance(cls, type) and issubclass(cls, Sampler)) or not cls.name:
        raise TypeError("register_sampler expects a Sampler subclass with a non-empty 'name'.")
    SAMPLERS[cls.name] = cls
    return cls


def get_sampler(sampler="gibbs", options=None):
    """Return a sampler instance.

    Args:
        sampler (str or Sampler): registry name (e.g., 'gibbs', 'gibbs_update', 'hmc') or an existing instance.
        options (dict): options for the sampler, e.g., {'step_size': 0.5} for 'hmc'.
    """
    if isinstance(sampler, Sampler):
        if options:
            raise ValueError("'sampler_options' cannot be combined with an already-constructed sampler instance.")
        return sampler
    if sampler not in SAMPLERS:
        raise ValueError(f"Unknown sampler {sampler!r}. Choose from {sorted(SAMPLERS)}.")
    return SAMPLERS[sampler](**(options or {}))
