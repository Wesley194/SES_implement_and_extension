"""Paper-aligned Cross-Entropy Method (SES, ICML 2026 Algorithm 1)."""
from typing import List, Tuple

import numpy as np

from algorithms.base import BaseOptimizer


class CEMOptimizer(BaseOptimizer):
    """Diagonal Gaussian CEM with persistent Top-K elite pool and variance momentum."""

    is_multi_objective = False

    def __init__(
        self,
        dim: int,
        n_obj: int = 1,
        seed: int = 0,
        elite: int = 5,
        gamma: float = 1e-5,
        var_min: float = 1e-6,
        **kwargs,
    ):
        super().__init__(dim=dim, n_obj=n_obj, seed=seed)
        self.elite = int(elite)
        self.gamma = float(gamma)
        self.var_min = float(var_min)

        # Prior-matched initialization: N(0, I)
        self.mu = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.pool: List[Tuple[np.ndarray, float]] = []

    def ask(self, n: int) -> np.ndarray:
        eps = self.rng.standard_normal((n, self.dim))
        return self.mu[None, :] + np.sqrt(self.var)[None, :] * eps

    def tell(self, X: np.ndarray, Y: np.ndarray) -> None:
        if len(X) == 0:
            return
        y = Y[:, 0]
        for u, s in zip(X, y):
            self.pool.append((u.copy(), float(s)))

        # Sort pool descending and prune to Top-K elites (Algorithm 1)
        self.pool.sort(key=lambda item: item[1], reverse=True)
        self.pool = self.pool[: self.elite]

        U = np.stack([u for u, _ in self.pool], axis=0)
        hat_mu = U.mean(axis=0)
        hat_var = np.maximum(U.var(axis=0), self.var_min)

        self.mu = (1.0 - self.gamma) * hat_mu + self.gamma * self.mu
        self.var = (1.0 - self.gamma) * hat_var + self.gamma * self.var