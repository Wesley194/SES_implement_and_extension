"""Pluggable 2D Grid GNN + Pairwise RankNet surrogate for SOP and MOP."""
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algorithms.base import select_nd_top_k
from surrogates.base import BaseSurrogate


def build_grid_adj(h: int, w: int, device: torch.device) -> torch.Tensor:
    """Build symmetric normalized adjacency D^{-1/2} A D^{-1/2} for a 2D 4-neighbor grid."""
    n = h * w
    adj = torch.eye(n, dtype=torch.float32, device=device)
    for r in range(h):
        for c in range(w):
            u = r * w + c
            if r + 1 < h:
                v = (r + 1) * w + c
                adj[u, v] = 1.0
                adj[v, u] = 1.0
            if c + 1 < w:
                v = r * w + (c + 1)
                adj[u, v] = 1.0
                adj[v, u] = 1.0

    deg = adj.sum(dim=1).clamp(min=1.0)
    deg_inv_sqrt = deg.pow(-0.5)
    return deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]


def make_pos_feats(h: int, w: int) -> np.ndarray:
    """Precompute normalized 2D spatial coordinates (h*w, 2) in [-1, 1]."""
    ys = np.linspace(-1.0, 1.0, h) if h > 1 else np.zeros(1)
    xs = np.linspace(-1.0, 1.0, w) if w > 1 else np.zeros(1)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.concatenate([yy.reshape(-1, 1), xx.reshape(-1, 1)], axis=1).astype(np.float32)


def vecs_to_grid_features(
    vecs: np.ndarray, c_dim: int, pos_feats: np.ndarray
) -> np.ndarray:
    """Convert batch of low-freq vectors (B, C*H*W) to node features (B, H*W, C+2)."""
    b = vecs.shape[0]
    n_nodes = pos_feats.shape[0]
    ch_feats = vecs.reshape(b, c_dim, n_nodes).transpose(0, 2, 1).astype(np.float32)
    pos_batch = np.broadcast_to(pos_feats[None, :, :], (b, n_nodes, 2))
    return np.concatenate([ch_feats, pos_batch], axis=-1)


class GridGNNSurrogateNet(nn.Module):
    """2-layer residual GCN with mean+max readout outputting (B, out_dim) rank scores."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 1,
        hidden_dim: int = 32,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.conv1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """x: (B, N, in_dim), adj_norm: (N, N) -> scores: (B, out_dim)."""
        h = F.silu(self.in_proj(x))
        h = h + self.drop(F.silu(self.norm1(self.conv1(torch.matmul(adj_norm, h)))))
        h = h + self.drop(F.silu(self.norm2(self.conv2(torch.matmul(adj_norm, h)))))
        pooled = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=-1)
        return self.head(pooled)


class GNNRankSurrogate(BaseSurrogate):
    """Online Grid GNN surrogate trained with Pairwise RankNet loss."""

    def __init__(
        self,
        latent_shape: Tuple[int, int, int] = (4, 64, 64),
        level: int = 3,
        hidden_dim: int = 32,
        dropout: float = 0.15,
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

        self.adj_norm = build_grid_adj(self.ll_h, self.ll_w, self.device)
        self.pos_feats = make_pos_feats(self.ll_h, self.ll_w)
        self.model: Optional[GridGNNSurrogateNet] = None
        self._n_obj: Optional[int] = None

    def _ensure_model(self, n_obj: int) -> None:
        if self.model is None or self._n_obj != n_obj:
            self._n_obj = n_obj
            self.model = GridGNNSurrogateNet(
                in_dim=self.c_dim + 2,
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

        feats = vecs_to_grid_features(X, self.c_dim, self.pos_feats)
        x_all = torch.tensor(feats, dtype=torch.float32, device=self.device)
        y_all = torch.tensor(Y_2d, dtype=torch.float32, device=self.device)

        # Precompute valid pairwise masks per objective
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
            preds = self.model(x_all, self.adj_norm)  # (N, n_obj)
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
        feats = vecs_to_grid_features(X, self.c_dim, self.pos_feats)
        x_t = torch.tensor(feats, dtype=torch.float32, device=self.device)
        return self.model(x_t, self.adj_norm).cpu().numpy().astype(np.float64)

    def screen(self, X_cand: np.ndarray, k: int, is_mo: bool = False) -> np.ndarray:
        """Exploit/Explore screening: preserves original explore_ratio for both SOP & MOP."""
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