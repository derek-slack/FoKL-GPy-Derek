"""Cost functions for comparing a fitted model with data. See 'base.py' to add one."""
from FoKL.cost_functions.base import CostFunction, COST_FUNCTIONS, get_cost, register_cost
from FoKL.cost_functions.metrics import RMSE, Coverage, NegativeLogLikelihood

__all__ = ["CostFunction", "COST_FUNCTIONS", "get_cost", "register_cost", "RMSE", "Coverage", "NegativeLogLikelihood"]
