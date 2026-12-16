"""Algorithm registry for unified SOP and MOP optimizers."""
from algorithms.base import BaseOptimizer
from algorithms.best_of_n import BoNOptimizer
from algorithms.cem import CEMOptimizer
from algorithms.cma_es import CMAOptimizer
from algorithms.nsga2 import NSGA2Optimizer


def _make_cma_full(dim: int, n_obj: int = 1, seed: int = 0, **kwargs):
    return CMAOptimizer(dim=dim, n_obj=n_obj, seed=seed, diag=False, **kwargs)


def _make_cma_diag(dim: int, n_obj: int = 1, seed: int = 0, **kwargs):
    return CMAOptimizer(dim=dim, n_obj=n_obj, seed=seed, diag=True, **kwargs)


ALGORITHMS = {
    "bon": BoNOptimizer,
    "cem": CEMOptimizer,
    "cma": _make_cma_full,
    "cma_diag": _make_cma_diag,
    "nsga2": NSGA2Optimizer,
}


def build_optimizer(name: str, dim: int, n_obj: int = 1, seed: int = 0, **kwargs) -> BaseOptimizer:
    key = name.lower()
    if key not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm '{name}'. Available: {list(ALGORITHMS.keys())}")
    return ALGORITHMS[key](dim=dim, n_obj=n_obj, seed=seed, **kwargs)