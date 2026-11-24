"""
nnue_features.py - sparse binary feature layout for an NNUE-style afterstate value network.

An "afterstate" is the position right after a piece is locked (and any lines cleared):
board + hold slot + the pieces still known in the queue + B2B flag + combo.
The same layout also encodes the parent position, so a candidate's accumulator can be
computed as parent_accumulator + (features added) - (features removed).

Layout (544 inputs):
    [  0, 200)  cell occupied               20 visible rows x 10 columns
    [200, 410)  column height one-hot       10 columns x 21 values (0..20)
    [410, 491)  adjacent height difference  9 pairs x 9 values (clipped to -4..4)
    [491, 499)  hold piece                  7 pieces + 'empty'
    [499, 534)  queue slot k x piece        5 slots x 7 pieces
    [534, 536)  back-to-back flag
    [536, 544)  combo bucket                min(max(combo + 1, 0), 7)
Not encoded (not in this environment): garbage, opponent board. Add them as extra blocks.
"""
from typing import Iterable, Optional, Set

import numpy as np

H, W = 20, 10
PIECES = "IJLOSTZ"
PIDX = {p: i for i, p in enumerate(PIECES)}

CELL_BASE = 0
H_BASE = CELL_BASE + H * W
D_BASE = H_BASE + W * (H + 1)
HOLD_BASE = D_BASE + (W - 1) * 9
Q_BASE = HOLD_BASE + 8
B2B_BASE = Q_BASE + 5 * 7
COMBO_BASE = B2B_BASE + 2
N_FEAT = COMBO_BASE + 8


def column_heights(vis: np.ndarray) -> np.ndarray:
    return np.where(vis.any(axis=0), H - np.argmax(vis, axis=0), 0)


def board_features(vis: np.ndarray) -> Set[int]:
    """vis: 20x10 bool array, row 0 = top of the visible field."""
    ys, xs = np.nonzero(vis)
    idx = set((CELL_BASE + ys * W + xs).tolist())
    h = column_heights(vis)
    for c in range(W):
        idx.add(H_BASE + c * (H + 1) + int(h[c]))
    for c in range(W - 1):
        idx.add(D_BASE + c * 9 + int(np.clip(h[c + 1] - h[c], -4, 4)) + 4)
    return idx


def context_features(hold: Optional[str], queue: Iterable[str], b2b: bool, combo: int) -> Set[int]:
    idx = {HOLD_BASE + (PIDX[hold] if hold in PIDX else 7)}
    for k, p in enumerate(list(queue)[:5]):
        idx.add(Q_BASE + k * 7 + PIDX[p])
    idx.add(B2B_BASE + int(bool(b2b)))
    idx.add(COMBO_BASE + min(max(combo + 1, 0), 7))
    return idx


def afterstate_features(vis: np.ndarray, hold: Optional[str], queue: Iterable[str],
                        b2b: bool, combo: int) -> Set[int]:
    return board_features(vis) | context_features(hold, queue, b2b, combo)


class Accumulator:
    """Float32 stand-in for the NNUE feature transformer, for testing the update logic."""

    def __init__(self, width: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = (rng.standard_normal((N_FEAT, width)) * 0.1).astype(np.float32)
        self.b = (rng.standard_normal(width) * 0.1).astype(np.float32)

    def full(self, active: Set[int]) -> np.ndarray:
        return self.b + self.W[sorted(active)].sum(axis=0)

    def update(self, acc: np.ndarray, old: Set[int], new: Set[int]):
        add, rem = new - old, old - new
        if add:
            acc = acc + self.W[sorted(add)].sum(axis=0)
        if rem:
            acc = acc - self.W[sorted(rem)].sum(axis=0)
        return acc, len(add) + len(rem)
