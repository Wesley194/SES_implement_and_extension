"""Best-of-N (random search) optimizer supporting both SOP and MOP."""
import numpy as np

from algorithms.base import BaseOptimizer


class BoNOptimizer(BaseOptimizer):
    is_multi_objective = True

    def ask(self, n: int) -> np.ndarray:
        return self.rng.standard_normal((n, self.dim))

    def tell(self, X: np.ndarray, Y: np.ndarray) -> None:
        pass