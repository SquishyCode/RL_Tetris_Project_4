"""
shaping.py - potential-based reward shaping for afterstate TD learning.

Shaped reward on moving from afterstate a_t to a_{t+1}:   r' = r + gamma * PHI(a_{t+1}) - PHI(a_t)
so the network learns the residual V'(a) = V(a) - PHI(a), and play scores a candidate as
    r + gamma * (PHI(a) + V'(a)).        PHI(terminal) = 0.

Modes (all use lam * (...), every term normalized to [0, 1]):
  none : PHI = 0
  A    : -w_holes*holes_n - w_bump*bump_n - w_height*height_n + w_b2b*b2b_n
           bump = sum |height differences| over all adjacent columns
           height_n = clip((max_height - 10) / 10, 0, 1)
  B    : same, except
           bump = bumpiness after deleting the lowest column from the height list (a deep well is free)
           height_n = clip((max_height + pending_garbage - 12) / 8, 0, 1) ** 2   ("danger")
The coefficients are initial guesses to be ablated, not tuned values.
"""
from dataclasses import asdict, dataclass

import numpy as np

from tetris import features as nf

H, W = 20, 10


@dataclass
class Shaping:
    mode: str = "none"        # none | A | B
    lam: float = 0.3
    w_holes: float = 1.0
    w_bump: float = 0.3
    w_height: float = 0.5
    w_b2b: float = 0.2

    def __post_init__(self):
        assert self.mode in ("none", "A", "B"), f"unknown shaping mode {self.mode!r}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d) -> "Shaping":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def board_stats(vis: np.ndarray):
    """(column heights, holes) of a 20x10 visible board (row 0 = top)."""
    h = nf.column_heights(vis).astype(int)
    holes = 0
    for x in range(W):
        if h[x] > 0:
            holes += int(h[x] - vis[H - h[x]:, x].sum())
    return h, holes


def potential(vis: np.ndarray, chain: int, pending: int, sh: Shaping) -> float:
    """PHI of an afterstate: visible board, back-to-back chain length, pending garbage rows."""
    if sh.mode == "none":
        return 0.0
    h, holes = board_stats(vis)
    maxh = int(h.max())
    if sh.mode == "A":
        bump = int(np.abs(np.diff(h)).sum())
        height_n = float(np.clip((maxh - 10) / 10, 0.0, 1.0))
    else:  # B
        bump = int(np.abs(np.diff(np.delete(h, int(np.argmin(h))))).sum())
        height_n = float(np.clip((maxh + pending - 12) / 8, 0.0, 1.0)) ** 2
    holes_n = min(holes, 20) / 20
    bump_n = min(bump, 40) / 40
    b2b_n = min(int(chain), 4) / 4
    return float(sh.lam * (-sh.w_holes * holes_n - sh.w_bump * bump_n
                           - sh.w_height * height_n + sh.w_b2b * b2b_n))
