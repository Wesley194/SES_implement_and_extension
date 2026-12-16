"""CMA-ES and Sep-CMA-ES optimizer wrapper around pycma."""
import cma
import numpy as np

from algorithms.base import BaseOptimizer


class CMAOptimizer(BaseOptimizer):
    is_multi_objective = False

    def __init__(
        self,
        dim: int,
        n_obj: int = 1,
        seed: int = 0,
        diag: bool = False,
        sigma0: float = 0.8,
        pop_size: int = 10,
        warm_start_from_init: bool = True,
        **kwargs,
    ):
        super().__init__(dim=dim, n_obj=n_obj, seed=seed)
        self.diag = diag
        self.sigma0 = sigma0
        self.pop_size = max(4, int(pop_size))
        self.seed = int(seed)
        self.warm_start_from_init = warm_start_from_init
        self._es = None

    def _init_es(self, x0: np.ndarray) -> None:
        inopts = {
            "seed": self.seed,
            "popsize": self.pop_size,
            "CMA_diagonal": self.diag,
            "verbose": -9,
            "verb_log": 0,
        }
        self._es = cma.CMAEvolutionStrategy(x0.tolist(), self.sigma0, inopts)

    def ask(self, n: int) -> np.ndarray:
        if self._es is None:
            self._init_es(np.zeros(self.dim, dtype=np.float64))
        # pycma 支援 ask(number=n)，可直接配合 surrogate oversampling
        sols = self._es.ask(number=n)
        return np.asarray(sols, dtype=np.float64)

    def tell(self, X: np.ndarray, Y: np.ndarray) -> None:
        if len(X) == 0:
            return
        y = Y[:, 0]

        # Gen 0：用初始採樣（Random 或 LHS）的精英均值啟動 CMA-ES
        if self._es is None:
            if self.warm_start_from_init:
                k_elite = max(2, len(X) // 4)
                x0 = X[np.argsort(-y)[:k_elite]].mean(axis=0)
            else:
                x0 = np.zeros(self.dim, dtype=np.float64)
            self._init_es(x0)
            return

        # 避免最後一代殘餘 budget 導致 len(X) 不足 popsize 而報錯
        if len(X) < self.pop_size:
            return

        # pycma 預設最小化，目標分數取負號
        self._es.tell(X[: self.pop_size].tolist(), (-y[: self.pop_size]).tolist())