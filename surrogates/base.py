"""Base pluggable surrogate interface for SOP and MOP pre-screening."""
from abc import ABC, abstractmethod

import numpy as np

from algorithms.base import select_nd_top_k


class BaseSurrogate(ABC):
    """Pluggable online surrogate model for candidate pre-screening."""

    def __init__(self, **kwargs):
        pass

    @abstractmethod
    def fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        """Train or update surrogate on evaluated history X:(N, dim), Y:(N, n_obj)."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict scores/ranks for candidates X:(M, dim). Returns shape (M, n_obj)."""
        raise NotImplementedError

    def screen(self, X_cand: np.ndarray, k: int, is_mo: bool = False) -> np.ndarray:
        """Select k most promising candidate indices from X_cand:(M, dim)."""
        m = len(X_cand)
        if k >= m:
            return np.arange(m, dtype=int)

        pred = np.asarray(self.predict(X_cand), dtype=np.float64)
        if pred.ndim == 1:
            pred = pred[:, None]

        if is_mo and pred.shape[1] >= 2:
            return select_nd_top_k(pred, k=k)
        return np.argsort(-pred[:, 0])[:k]