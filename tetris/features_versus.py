"""
features_versus.py - extends the 544-feature afterstate layout with versus information.

    [544, 556)  pending incoming garbage   min(pending, 11)           (12 values)
    [556, 577)  opponent stack height      0..20                      (21 values)
Output bucket: own max stack height // 3, clipped to 0..7 (the NNUE "layer stack" selector).
"""
from typing import Iterable, Optional, Tuple

import numpy as np

from tetris import features as nf

GARB_BASE = nf.N_FEAT
OPP_BASE = GARB_BASE + 12
N_FEAT_V = OPP_BASE + 21
N_BUCKETS = 8


def encode(vis: np.ndarray, hold: Optional[str], queue: Iterable[str], b2b: bool, combo: int,
           pending: int, opp_height: int) -> Tuple[np.ndarray, int]:
    idx = nf.afterstate_features(vis, hold, queue, b2b, combo)
    idx.add(GARB_BASE + min(int(pending), 11))
    idx.add(OPP_BASE + min(int(opp_height), 20))
    own_h = int(nf.column_heights(vis).max())
    return np.array(sorted(idx), dtype=np.int64), min(own_h // 3, N_BUCKETS - 1)
