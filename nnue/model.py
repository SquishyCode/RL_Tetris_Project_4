"""
nnue_model.py - NNUE-style afterstate value network.

  sparse active features -> EmbeddingBag(sum) + bias   (the "accumulator", width W)
  -> clipped ReLU -> Linear(W, H1) -> clipped ReLU -> Linear(H1, H2) -> clipped ReLU
  -> Linear(H2, N_BUCKETS)  and the output is picked by the height bucket.

The first layer is exactly what an incremental accumulator updates at inference time;
quantization is not implemented yet (float32 only).
"""
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from tetris.features_versus import N_BUCKETS, N_FEAT_V


def crelu(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, 1.0)


class NNUE(nn.Module):
    def __init__(self, n_feat: int = N_FEAT_V, width: int = 128, h1: int = 32, h2: int = 32,
                 n_buckets: int = N_BUCKETS):
        super().__init__()
        self.cfg = dict(n_feat=n_feat, width=width, h1=h1, h2=h2, n_buckets=n_buckets)
        self.ft = nn.EmbeddingBag(n_feat, width, mode="sum")
        self.ft_bias = nn.Parameter(torch.zeros(width))
        self.l1 = nn.Linear(width, h1)
        self.l2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, n_buckets)
        nn.init.normal_(self.ft.weight, std=0.05)
        nn.init.zeros_(self.out.bias)

    def forward(self, flat_idx: torch.Tensor, offsets: torch.Tensor, bucket: torch.Tensor):
        x = crelu(self.ft(flat_idx, offsets) + self.ft_bias)
        x = crelu(self.l1(x))
        x = crelu(self.l2(x))
        return self.out(x).gather(1, bucket.view(-1, 1)).squeeze(1)


def collate(items: Sequence[Tuple[np.ndarray, int]]):
    """items: [(active_feature_indices, bucket), ...] -> tensors for NNUE.forward."""
    lens = np.array([len(i) for i, _ in items])
    flat = torch.from_numpy(np.concatenate([i for i, _ in items])).long()
    offsets = torch.from_numpy(np.concatenate([[0], np.cumsum(lens)[:-1]])).long()
    bucket = torch.tensor([b for _, b in items], dtype=torch.long)
    return flat, offsets, bucket


@torch.no_grad()
def evaluate(net: NNUE, items: Sequence[Tuple[np.ndarray, int]]) -> np.ndarray:
    return net(*collate(items)).numpy()


def save(net: NNUE, path: str, meta: dict = None):
    """meta: plain-python training metadata (e.g. shaping settings, gamma) kept with the weights."""
    torch.save({"cfg": net.cfg, "state": net.state_dict(), "meta": meta or {}}, path)


def load(path: str) -> NNUE:
    d = torch.load(path, map_location="cpu")
    net = NNUE(**d["cfg"])
    net.load_state_dict(d["state"])
    net.meta = d.get("meta", {})
    return net