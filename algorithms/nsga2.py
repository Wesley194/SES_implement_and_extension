"""NSGA-II optimizer with distribution-preserving SLERP + Gaussian rotation."""
import numpy as np

from algorithms.base import (
    BaseOptimizer,
    crowding_distance,
    fast_non_dominated_sort,
    select_nd_top_k,
)


def _slerp_and_rotate(
    u1: np.ndarray, u2: np.ndarray, beta: float, rng: np.random.Generator
) -> np.ndarray:
    t = rng.uniform(0.2, 0.8)
    n1, n2 = np.linalg.norm(u1), np.linalg.norm(u2)
    v1, v2 = u1 / (n1 + 1e-8), u2 / (n2 + 1e-8)
    omega = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))

    if omega < 1e-5:
        v = (1.0 - t) * v1 + t * v2
        v /= np.linalg.norm(v) + 1e-8
    else:
        v = (np.sin((1.0 - t) * omega) * v1 + np.sin(t * omega) * v2) / np.sin(omega)

    child = v * ((1.0 - t) * n1 + t * n2)
    return np.sqrt(max(0.0, 1.0 - beta ** 2)) * child + beta * rng.standard_normal(child.shape)


class NSGA2Optimizer(BaseOptimizer):
    is_multi_objective = True

    def __init__(
        self,
        dim: int,
        n_obj: int = 2,
        seed: int = 0,
        pop_size: int = 20,
        beta_init: float = 0.35,
        beta_min: float = 0.10,
        decay_gens: int = 20,
        **kwargs,
    ):
        super().__init__(dim=dim, n_obj=n_obj, seed=seed)
        self.pop_size = int(pop_size)
        self.beta_init = beta_init
        self.beta_min = beta_min
        self.decay_gens = max(1, int(decay_gens))

        self.pop_X = None
        self.pop_Y = None
        self._gen = 0

    def ask(self, n: int) -> np.ndarray:
        if self.pop_X is None or len(self.pop_X) < 2:
            return self.rng.standard_normal((n, self.dim))

        fronts, ranks = fast_non_dominated_sort(self.pop_Y)
        cd = np.zeros(len(self.pop_X), dtype=np.float64)
        for f in fronts:
            cd[f] = crowding_distance(self.pop_Y, f)

        progress = min(1.0, self._gen / self.decay_gens)
        beta = self.beta_init - (self.beta_init - self.beta_min) * progress

        def pick_parent() -> int:
            a, b = self.rng.choice(len(self.pop_X), size=2, replace=False)
            if ranks[a] != ranks[b]:
                return int(a if ranks[a] < ranks[b] else b)
            return int(a if cd[a] > cd[b] else b)

        children = [
            _slerp_and_rotate(self.pop_X[pick_parent()], self.pop_X[pick_parent()], beta, self.rng)
            for _ in range(n)
        ]
        return np.asarray(children, dtype=np.float64)

    def tell(self, X: np.ndarray, Y: np.ndarray) -> None:
        if len(X) == 0:
            return
        if self.pop_X is None:
            comb_X, comb_Y = X.copy(), Y.copy()
        else:
            comb_X = np.vstack([self.pop_X, X])
            comb_Y = np.vstack([self.pop_Y, Y])

        keep_idx = select_nd_top_k(comb_Y, k=self.pop_size)
        self.pop_X = comb_X[keep_idx]
        self.pop_Y = comb_Y[keep_idx]
        self._gen += 1