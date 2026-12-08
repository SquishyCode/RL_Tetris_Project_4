"""
teacher.py - a hand-tuned stacking heuristic used to bootstrap the NNUE, plus numpy-only helpers.

HeuristicAgent has the same interface as the agents in agents.py: choose(me, opp, cands).
It scores each placement with the classic aggregate-height / holes / bumpiness / lines weights
(Lee 2013) plus the immediate attack and garbage-rise terms from game.Player.preview().
The weights are NOT tuned for this engine; treat the agent as a decent teacher, not a target.
"""
import numpy as np

H = 20
W_AGG, W_LINES, W_HOLES, W_BUMP = -0.510066, 0.760666, -0.35663, -0.184483


def board_stats(vis: np.ndarray):
    """(aggregate height, holes, bumpiness, max height) of a 20x10 bool board, row 0 = top."""
    h = np.where(vis.any(axis=0), H - np.argmax(vis, axis=0), 0)
    holes = int((h - vis.sum(axis=0)).sum())
    bump = int(np.abs(np.diff(h)).sum())
    return int(h.sum()), holes, bump, int(h.max())


def board_value(vis: np.ndarray) -> float:
    """Quality of a board alone (no lines term: clearing lines shows up as lower height)."""
    agg, holes, bump, _ = board_stats(vis)
    return W_AGG * agg + W_HOLES * holes + W_BUMP * bump


class HeuristicAgent:
    def __init__(self, eps: float = 0.0, seed: int = 0, w_attack: float = 2.0, w_rise: float = 1.5):
        self.eps, self.w_attack, self.w_rise = eps, w_attack, w_rise
        self.rng = np.random.default_rng(seed)

    def choose(self, me, opp, cands):
        ok = [c for c in cands if not c.result.topped_out] or list(cands)
        if self.eps > 0 and self.rng.random() < self.eps:
            return ok[int(self.rng.integers(len(ok)))], None
        best, best_s = None, -1e18
        for c in ok:
            out = me.preview(c)
            s = (board_value(c.result.occ[20:40, 1:11]) + W_LINES * c.result.lines
                 + self.w_attack * out.attack - self.w_rise * out.rise)
            if s > best_s:
                best, best_s = c, s
        return best, None


# ---------------------------------------------------------------- dataset helpers (numpy only)
def pack(rows):
    """rows: [(idx array, bucket, board_value, phi, decision_id), ...] -> CSR-style arrays."""
    lens = np.array([len(r[0]) for r in rows], dtype=np.int64)
    return {
        "flat": np.concatenate([r[0] for r in rows]).astype(np.int32),
        "offsets": np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
        "bucket": np.array([r[1] for r in rows], dtype=np.int16),
        "h": np.array([r[2] for r in rows], dtype=np.float32),
        "phi": np.array([r[3] for r in rows], dtype=np.float32),
        "dec": np.array([r[4] for r in rows], dtype=np.int64),
    }


def make_labels(h, phi, mu=None, sd=None, k=1.5):
    """Squash heuristic board values into (-1, 1), centered on the dataset mean, then subtract
    the shaping potential: the network predicts V' = V - PHI (PHI = 0 when shaping is off)."""
    mu = float(h.mean()) if mu is None else mu
    sd = float(h.std()) if sd is None else sd
    y = np.tanh((h - mu) / (k * sd)) - phi
    return y.astype(np.float32), mu, sd


def top1_and_regret(pred, y, dec):
    """Within each decision (group of candidates), does argmax(pred) pick a candidate whose
    label is the best one? Returns (top-1 agreement, mean label regret, random-choice top-1)."""
    order = np.argsort(dec, kind="stable")
    pred, y, dec = pred[order], y[order], dec[order]
    starts = np.r_[0, np.flatnonzero(np.diff(dec)) + 1]
    ends = np.r_[starts[1:], len(dec)]
    hit = regret = rand = 0.0
    for s, e in zip(starts, ends):
        k = s + int(np.argmax(pred[s:e]))
        best = y[s:e].max()
        hit += float(y[k] >= best - 1e-9)
        regret += float(best - y[k])
        rand += 1.0 / (e - s)
    n = len(starts)
    return hit / n, regret / n, rand / n
