"""Base ask/tell optimizer interface and shared Pareto ranking utilities."""
from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np


def fast_non_dominated_sort(objs: np.ndarray) -> Tuple[List[List[int]], np.ndarray]:
    """Non-dominated sorting for maximization. objs shape: (N, M)."""
    n = len(objs)
    if n == 0:
        return [], np.empty(0, dtype=int)

    dom_sets: List[List[int]] = [[] for _ in range(n)]
    dom_counts = np.zeros(n, dtype=int)
    ranks = np.zeros(n, dtype=int)
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if np.all(objs[p] >= objs[q]) and np.any(objs[p] > objs[q]):
                dom_sets[p].append(q)
            elif np.all(objs[q] >= objs[p]) and np.any(objs[q] > objs[p]):
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    ranks[q] = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)

    fronts.pop()
    return fronts, ranks


def crowding_distance(objs: np.ndarray, front: List[int]) -> np.ndarray:
    """Compute NSGA-II crowding distance for a single front."""
    dist = np.zeros(len(front), dtype=np.float64)
    if len(front) <= 2:
        dist[:] = np.inf
        return dist

    f_objs = objs[front]
    for m in range(objs.shape[1]):
        order = np.argsort(f_objs[:, m])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = f_objs[order[-1], m] - f_objs[order[0], m]
        if span < 1e-12:
            continue
        for k in range(1, len(front) - 1):
            dist[order[k]] += (f_objs[order[k + 1], m] - f_objs[order[k - 1], m]) / span
    return dist


def select_nd_top_k(objs: np.ndarray, k: int) -> np.ndarray:
    """Select top-k indices using non-dominated fronts + crowding distance."""
    n = len(objs)
    if k >= n:
        return np.arange(n, dtype=int)

    fronts, _ = fast_non_dominated_sort(objs)
    selected: List[int] = []
    for f in fronts:
        if len(selected) + len(f) <= k:
            selected.extend(f)
        else:
            remain = k - len(selected)
            cd = crowding_distance(objs, f)
            top_local = np.argsort(-cd)[:remain]
            selected.extend([f[idx] for idx in top_local])
            break
    return np.asarray(selected, dtype=int)


class BaseOptimizer(ABC):
    """Unified ask/tell interface for both SOP and MOP optimizers."""

    is_multi_objective: bool = False

    def __init__(self, dim: int, n_obj: int = 1, seed: int = 0, **kwargs):
        self.dim = dim
        self.n_obj = n_obj
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def ask(self, n: int) -> np.ndarray:
        """Propose n candidate vectors u in subspace. Returns shape (n, dim)."""
        raise NotImplementedError

    @abstractmethod
    def tell(self, X: np.ndarray, Y: np.ndarray) -> None:
        """Update internal state with evaluated candidates X:(k, dim), Y:(k, n_obj)."""
        raise NotImplementedError