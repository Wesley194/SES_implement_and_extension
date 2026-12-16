"""Surrogate registry for pluggable pre-screening models."""
from typing import Optional

from surrogates.base import BaseSurrogate
from surrogates.cnn_rank import CNNRankSurrogate
from surrogates.gnn_rank import GNNRankSurrogate

SURROGATES = {
    "none": None,
    "cnn_rank": CNNRankSurrogate,
    "gnn_rank": GNNRankSurrogate,
}


def build_surrogate(name: str, **kwargs) -> Optional[BaseSurrogate]:
    key = name.lower()
    if key not in SURROGATES:
        raise ValueError(f"Unknown surrogate '{name}'. Available: {list(SURROGATES.keys())}")
    cls = SURROGATES[key]
    return None if cls is None else cls(**kwargs)