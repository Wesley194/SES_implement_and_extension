"""Unified search engine combining Space + Sampler + Optimizer + optional Surrogate."""
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from algorithms.base import BaseOptimizer, fast_non_dominated_sort
from samplers import BaseSampler, GaussianRandomSampler
from surrogates.base import BaseSurrogate


@dataclass
class SearchResult:
    """Unified output container for both SOP (K=1) and MOP (K=|PF|) runs."""

    opt_rewards: List[str]
    eval_rewards: List[str]
    nre_records: List[Dict]            # [{"nre": 1, "gen": 0, "scores": {...}}, ...]
    selected_indices: List[int]        # 0-based indices into nre_records
    selected_x0s: List[np.ndarray]     # Full latent noises x0 for selected solutions
    selected_scores: np.ndarray        # Shape (K, len(opt_rewards))

    @property
    def is_multi_objective(self) -> bool:
        return len(self.opt_rewards) >= 2

    def to_json_dict(self, run_tag: str, prompt: str, seed: int) -> Dict:
        return {
            "run_tag": run_tag,
            "prompt": prompt,
            "seed": int(seed),
            "opt_rewards": self.opt_rewards,
            "eval_rewards": self.eval_rewards,
            "nre_scores": self.nre_records,
            "selected_indices": [int(i) for i in self.selected_indices],
        }


def _decode_u(space, u: np.ndarray) -> np.ndarray:
    """Adapter for spaces.LowFreqSpace."""
    if hasattr(space, "to_noise"):
        return space.to_noise(u)
    if hasattr(space, "decode"):
        return space.decode(u)
    if hasattr(space, "to_full"):
        return space.to_full(u)
    raise AttributeError("space must implement to_noise(u), decode(u), or to_full(u).")


def run_search(
    space,
    optimizer: BaseOptimizer,
    eval_fn: Callable[[np.ndarray], Dict[str, float]],
    opt_rewards: Sequence[str],
    eval_rewards: Sequence[str],
    budget: int,
    init_size: int = 20,
    batch_size: int = 10,
    sampler: Optional[BaseSampler] = None,
    surrogate: Optional[BaseSurrogate] = None,
    oversample_ratio: int = 5,
    warmup: int = 30,
    seed: int = 0,
) -> SearchResult:
    """
    Execute a unified SOP/MOP search under a strict NRE budget.

    Args:
        space: Low-frequency DWT space wrapper with `.dim` and `.decode(u)`.
        optimizer: ask/tell optimizer instance (e.g. BoN, CEM, CMA-ES, NSGA-II).
        eval_fn: Black-box evaluator `x0 -> Dict[reward_name, float]`.
        opt_rewards: Reward names actually optimized by the algorithm (1=SOP, >=2=MOP).
        eval_rewards: All reward names logged per NRE for cross-mode analysis.
        budget: Total number of true image generations (NRE).
        init_size: Number of initial samples (Gen 0).
        batch_size: Number of true evaluations per generation after Gen 0.
        sampler: Initial sampler (`random` or `lhs`). Defaults to GaussianRandomSampler.
        surrogate: Optional online surrogate model for oversample pre-screening.
        oversample_ratio: Candidate pool multiplier when surrogate is active.
        warmup: Minimum evaluated samples before activating surrogate screening.
        seed: Random seed for initial sampling.
    """
    opt_rewards = [r.lower() for r in opt_rewards]
    eval_rewards = [r.lower() for r in eval_rewards]
    for r in opt_rewards:
        if r not in eval_rewards:
            eval_rewards.append(r)

    is_mo = len(opt_rewards) >= 2
    if is_mo and not optimizer.is_multi_objective:
        raise ValueError(
            f"Optimizer {optimizer.__class__.__name__} is single-objective, "
            f"but got {len(opt_rewards)} opt_rewards: {opt_rewards}"
        )

    sampler = sampler if sampler is not None else GaussianRandomSampler()

    X_hist: List[np.ndarray] = []
    Y_opt_hist: List[np.ndarray] = []
    nre_records: List[Dict] = []

    def eval_batch(X_batch: np.ndarray, gen: int) -> np.ndarray:
        Y_batch = []
        for u in X_batch:
            x0 = _decode_u(space, u)
            score_dict = {k.lower(): float(v) for k, v in eval_fn(x0).items()}
            y_opt = np.array([score_dict[r] for r in opt_rewards], dtype=np.float64)

            X_hist.append(u.copy())
            Y_opt_hist.append(y_opt)
            nre_records.append(
                {
                    "nre": len(X_hist),
                    "gen": gen,
                    "scores": {r: score_dict[r] for r in eval_rewards if r in score_dict},
                }
            )
            Y_batch.append(y_opt)
        return np.asarray(Y_batch, dtype=np.float64)

    # --- Gen 0: Initial sampling ---
    n_init = min(init_size, budget)
    X_init = sampler.sample(n_init, space.dim, seed=seed + 100)
    Y_init = eval_batch(X_init, gen=0)
    optimizer.tell(X_init, Y_init)

    # --- Gen 1+: Evolutionary loop ---
    gen = 1
    while len(X_hist) < budget:
        k = min(batch_size, budget - len(X_hist))

        if surrogate is not None and len(X_hist) >= warmup and oversample_ratio > 1:
            X_arr = np.asarray(X_hist, dtype=np.float64)
            Y_arr = np.asarray(Y_opt_hist, dtype=np.float64)
            surrogate.fit(X_arr, Y_arr)

            X_pool = optimizer.ask(k * oversample_ratio)
            sel_idx = surrogate.screen(X_pool, k=k, is_mo=is_mo)
            X_next = X_pool[sel_idx]
        else:
            X_next = optimizer.ask(k)

        Y_next = eval_batch(X_next, gen=gen)
        optimizer.tell(X_next, Y_next)
        gen += 1

    # --- Extract final solution(s) ---
    Y_all = np.asarray(Y_opt_hist, dtype=np.float64)
    if is_mo:
        fronts, _ = fast_non_dominated_sort(Y_all)
        pf_idx = sorted(fronts[0], key=lambda idx: Y_all[idx, 0])
        selected_indices = pf_idx
    else:
        selected_indices = [int(np.argmax(Y_all[:, 0]))]

    selected_x0s = [_decode_u(space, X_hist[i]) for i in selected_indices]
    selected_scores = Y_all[selected_indices]

    return SearchResult(
        opt_rewards=opt_rewards,
        eval_rewards=eval_rewards,
        nre_records=nre_records,
        selected_indices=selected_indices,
        selected_x0s=selected_x0s,
        selected_scores=selected_scores,
    )