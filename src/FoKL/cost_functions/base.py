"""
Cost functions compare model predictions with data.

A cost is a subclass of 'CostFunction' with a 'name' and a '__call__' that returns a float:

    __call__(mean, data, bounds=None, modells=None, sigsqd=None)

    mean     (n,)    model mean over the draws
    data     (n,1)   observations
    bounds   (n, 2)  95% bounds, given if 'needs_bounds'
    modells  (n, M)  the model evaluated for each of the M draws, given if 'needs_draws'
    sigsqd   (M,)    observation variance of each draw, given if 'needs_draws'

Set 'needs_bounds = True' or 'needs_draws = True' to ask 'FoKL.score' for those inputs. 'FoKL.score' passes every
input to every cost, so a cost should take '**kwargs' and ignore what it does not use.
Register a cost with '@register_cost' and it can be used by name, e.g., 'model.score("my_cost")'.
"""


COST_FUNCTIONS = {}


class CostFunction:
    name = None  # registry key
    needs_bounds = False  # True if '__call__' uses 'bounds'
    needs_draws = False  # True if '__call__' uses 'modells' and 'sigsqd'

    def __call__(self, mean, data, bounds=None, modells=None, sigsqd=None):
        raise NotImplementedError


def register_cost(cls):
    """Class decorator: make a 'CostFunction' subclass available by its 'name'."""
    if not (isinstance(cls, type) and issubclass(cls, CostFunction)) or not cls.name:
        raise TypeError("register_cost expects a CostFunction subclass with a non-empty 'name'.")
    COST_FUNCTIONS[cls.name] = cls
    return cls


def get_cost(cost):
    """Return a cost function instance from its name, or pass through an existing instance."""
    if isinstance(cost, CostFunction):
        return cost
    if cost not in COST_FUNCTIONS:
        raise ValueError(f"Unknown cost function {cost!r}. Choose from {sorted(COST_FUNCTIONS)}.")
    return COST_FUNCTIONS[cost]()
