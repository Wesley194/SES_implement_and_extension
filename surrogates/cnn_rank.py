"""Pluggable 2D Residual CNN + Pairwise RankNet surrogate for SOP and MOP."""
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algorithms.base import select_nd_top_k
from surrogates.base import BaseSurrogate


def _make_coord_grid(h: int, w: int) -> np.ndarray:
    """Precompute normalized 2D spatial coordinate channels (2, H, W) in [-1, 1]."""
    ys = np.linspace(-1.0, 1.0, h) if h > 1 else np.zeros(1)
    xs = np.linspace(-1.0, 1.0, w) if w > 1 else np.zeros(1)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([yy, xx], axis=0).astype(np.float32)


def _vecs_to_cnn_tensor(
    vecs: np.ndarray,
    c_dim: int,
    ll_h: int,
    ll_w: int,
    coord_grid: Optional[np.ndarray],
    device: torch.device,
) -> torch.Tensor:
    """Reshape (B, C*H*W) -> (B, C [+ 2], H, W) tensor."""
    b = vecs.shape[0]
    grids = vecs.reshape(b, c_dim, ll_h, ll_w).astype(np.float32)
    if coord_grid is not None:
        coords = np.broadcast_to(coord_grid[None, :, :, :], (b, 2, ll_h, ll_w))
        grids = np.concatenate([grids, coords], axis=1)
    return torch.tensor(grids, dtype=torch.float32, device=device)


class ResidualCNNSurrogateNet(nn.Module):
    """Lightweight 2-block residual 3x3 CNN with GroupNorm and mean+max readout."""

    def __init__(
        self,
        in_channels: int,
        out_dim: int = 1,
        hidden_dim: int = 32,
        dropout: float = 0.15,
    ):
        super().__init__()
        num_groups = 4 if hidden_dim % 4 == 0 else 1

        self.stem = nn.Conv2d(in_channels, hidden_dim, kernel_size=1)
        self.conv1 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(num_groups, hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups, hidden_dim)
        self.drop = nn.Dropout2d(dropout)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C_in, H, W) -> scores: (B, out_dim)."""
        h = F.silu(self.stem(x))
        h = h + self.drop(F.silu(self.norm1(self.conv1(h))))
        h = h + self.drop(F.silu(self.norm2(self.conv2(h))))
        mean_pool = h.mean(dim=(-2, -1))
        max_pool = h.amax(dim=(-2, -1))
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.head(pooled)


class CNNRankSurrogate(BaseSurrogate):
    """Online 2D CNN surrogate trained with Pairwise RankNet loss."""

    def __init__(
        self,
        latent_shape: Tuple[int, int, int] = (4, 64, 64),
        level: int = 3,
        hidden_dim: int = 32,
        dropout: float = 0.15,
        use_coord_conv: bool = True,
        epochs: int = 40,
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        explore_ratio: float = 0.2,
        min_samples: int = 6,
        seed: int = 0,
        device: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        c_dim, h_dim, w_dim = latent_shape
        self.c_dim = c_dim
        self.ll_h = max(1, (h_dim + (1 << level) - 1) >> level)
        self.ll_w = max(1, (w_dim + (1 << level) - 1) >> level)
        self.expected_dim = self.c_dim * self.ll_h * self.ll_w

        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.use_coord_conv = use_coord_conv
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.explore_ratio = explore_ratio
        self.min_samples = min_samples

        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.coord_grid = _make_coord_grid(self.ll_h, self.ll_w) if use_coord_conv else None
        self.model: Optional[ResidualCNNSurrogateNet] = None
        self._n_obj: Optional[int] = None

    def _ensure_model(self, n_obj: int) -> None:
        if self.model is None or self._n_obj != n_obj:
            self._n_obj = n_obj
            in_ch = self.c_dim + (2 if self.use_coord_conv else 0)
            self.model = ResidualCNNSurrogateNet(
                in_channels=in_ch,
                out_dim=n_obj,
                hidden_dim=self.hidden_dim,
                dropout=self.dropout,
            ).to(self.device)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        if len(X) < self.min_samples:
            return
        assert X.shape[1] == self.expected_dim, (
            f"Expected vector dim {self.expected_dim} for grid "
            f"({self.c_dim}, {self.ll_h}, {self.ll_w}), got {X.shape[1]}"
        )

        Y_2d = Y[:, None] if Y.ndim == 1 else Y
        n_obj = Y_2d.shape[1]
        self._ensure_model(n_obj)

        x_all = _vecs_to_cnn_tensor(X, self.c_dim, self.ll_h, self.ll_w, self.coord_grid, self.device)
        y_all = torch.tensor(Y_2d, dtype=torch.float32, device=self.device)

        masks = []
        for m in range(n_obj):
            ym = y_all[:, m]
            diff_y = ym[:, None] - ym[None, :]
            masks.append(diff_y > 1e-4)

        if not any(mask.any() for mask in masks):
            return

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            preds = self.model(x_all)  # (N, n_obj)
            loss_sum = torch.tensor(0.0, device=self.device)
            valid_objs = 0
            for m, mask in enumerate(masks):
                if mask.any():
                    pm = preds[:, m]
                    diff_p = pm[:, None] - pm[None, :]
                    loss_sum = loss_sum + F.softplus(-diff_p[mask]).mean()
                    valid_objs += 1
            if valid_objs > 0:
                (loss_sum / valid_objs).backward()
                optimizer.step()
        self.model.eval()

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.zeros((len(X), 1), dtype=np.float64)
        x_t = _vecs_to_cnn_tensor(X, self.c_dim, self.ll_h, self.ll_w, self.coord_grid, self.device)
        return self.model(x_t).cpu().numpy().astype(np.float64)

    def screen(self, X_cand: np.ndarray, k: int, is_mo: bool = False) -> np.ndarray:
        """Exploit/Explore screening for both SOP and MOP."""
        m = len(X_cand)
        if k >= m or self.model is None:
            return np.arange(min(k, m), dtype=int)

        pred = self.predict(X_cand)
        n_explore = min(int(round(k * self.explore_ratio)), max(k - 1, 0))
        n_exploit = k - n_explore

        if is_mo and pred.shape[1] >= 2:
            exploit_idx = list(select_nd_top_k(pred, k=n_exploit))
        else:
            order = np.argsort(-pred[:, 0])
            exploit_idx = list(order[:n_exploit])

        chosen = list(exploit_idx)
        if n_explore > 0:
            chosen_set = set(chosen)
            rest = [i for i in range(m) if i not in chosen_set]
            if rest:
                extra = self.rng.choice(rest, size=min(n_explore, len(rest)), replace=False)
                chosen.extend(int(i) for i in extra)

        return np.asarray(chosen, dtype=int)