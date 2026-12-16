"""Initial latent subspace samplers (Gaussian Random & Gaussian-LHS)."""
import numpy as np
from scipy.stats import norm
from scipy.stats.qmc import LatinHypercube


class BaseSampler:
    """Base interface for sampling initial low-frequency vectors u ~ N(0, I)."""

    def sample(self, n: int, dim: int, seed: int = 0) -> np.ndarray:
        raise NotImplementedError


class GaussianRandomSampler(BaseSampler):
    """Standard i.i.d. N(0, I) random sampling."""

    def sample(self, n: int, dim: int, seed: int = 0) -> np.ndarray:
        if n <= 0:
            return np.empty((0, dim), dtype=np.float64)
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, dim))


class GaussianLHSSampler(BaseSampler):
    """Latin Hypercube Sampling mapped to N(0, I) via inverse CDF."""

    def sample(self, n: int, dim: int, seed: int = 0) -> np.ndarray:
        if n <= 0:
            return np.empty((0, dim), dtype=np.float64)
        qmc = LatinHypercube(d=dim, seed=seed)
        u_uniform = qmc.random(n=n)
        u_uniform = np.clip(u_uniform, 1e-6, 1.0 - 1e-6)
        return norm.ppf(u_uniform)


SAMPLERS = {
    "random": GaussianRandomSampler,
    "lhs": GaussianLHSSampler,
}


def get_sampler(name: str) -> BaseSampler:
    key = name.lower()
    if key not in SAMPLERS:
        raise ValueError(f"Unknown sampler '{name}'. Available: {list(SAMPLERS.keys())}")
    return SAMPLERS[key]()