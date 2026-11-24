"""
agents.py - move choosers. choose(me, opp, cands) -> (candidate, info)

  RandomAgent  : uniform over non-topping-out placements (sanity floor)
  GreedyAgent  : immediate attack minus a tiny stack penalty (sanity baseline, not a target)
  NNUEAgent    : depth-1, picks argmax of reward(c) + V(afterstate(c))

reward(c) = REWARD_SCALE * (attack generated - garbage that rises onto our board); a move that
tops out scores -1. Terminal win/loss (+1/-1) is handled by the trainer.
"""
import numpy as np

from tetris import features as nf
from tetris.features_versus import encode

REWARD_SCALE = 0.05


def _safe(cands):
    ok = [c for c in cands if not c.result.topped_out]
    return ok if ok else cands


class RandomAgent:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def choose(self, me, opp, cands):
        ok = _safe(cands)
        return ok[int(self.rng.integers(len(ok)))], None


class GreedyAgent:
    def choose(self, me, opp, cands):
        best, best_s = None, -1e18
        for c in _safe(cands):
            out = me.preview(c)
            vis = c.result.occ[20:40, 1:11]
            h = nf.column_heights(vis)
            holes = int(sum(vis[20 - h[x]:, x].size - vis[20 - h[x]:, x].sum() for x in range(10) if h[x]))
            s = 10 * out.attack - 3 * out.rise - 0.5 * holes - 0.1 * h.max() - 0.05 * h.sum() / 10
            if s > best_s:
                best, best_s = c, s
        return best, None


class NNUEAgent:
    """mode='incremental' (default): parent accumulator + feature diffs per candidate.
    mode='full': recompute every accumulator from scratch (same numbers, slower; for checking).
    `net` may be a torch NNUE (converted to numpy) or an NNUEInfer."""

    def __init__(self, net, eps: float = 0.0, seed: int = 0, reward_scale: float = REWARD_SCALE,
                 mode: str = "incremental"):
        from nnue.infer import NNUEInfer
        self.net = net if isinstance(net, NNUEInfer) else NNUEInfer.from_torch(net)
        self.eps, self.rs, self.mode = eps, reward_scale, mode
        self.rng = np.random.default_rng(seed)
        self.n_diff = 0      # features added+removed, summed over candidates
        self.n_active = 0    # active features, summed over candidates
        self.n_cands = 0

    def choose(self, me, opp, cands):
        opp_h = opp.max_height()
        items, rewards, term = [], [], []
        for c in cands:
            out = me.preview(c)
            hold, kq = me.afterstate_info(c)
            items.append(encode(c.result.occ[20:40, 1:11], hold, kq, out.b2b, out.combo,
                                out.new_pending, opp_h))
            t = c.result.topped_out
            term.append(t)
            rewards.append(-1.0 if t else self.rs * (out.attack - out.rise))

        net = self.net
        if self.mode == "incremental":
            p_idx, _ = encode(me.occ[20:40, 1:11], me.hold, me.queue, me.b2b, me.combo,
                              me.pending, opp_h)
            p_acc = net.full(p_idx)
            accs = np.empty((len(items), net.width), dtype=np.float32)
            for k, (idx, _) in enumerate(items):
                accs[k], d = net.update(p_acc, p_idx, idx)
                self.n_diff += d
        else:
            accs = np.stack([net.full(idx) for idx, _ in items])
        self.n_active += sum(len(i) for i, _ in items)
        self.n_cands += len(items)

        v = net.head(accs, np.array([b for _, b in items]))
        term_a = np.array(term)
        score = np.array(rewards) + np.where(term_a, 0.0, v)
        score = np.where(term_a, -10.0 + np.array(rewards), score)
        if self.eps > 0 and self.rng.random() < self.eps:
            ok = np.flatnonzero(~term_a)
            k = int(self.rng.choice(ok)) if len(ok) else int(np.argmax(score))
        else:
            k = int(np.argmax(score))
        idx, bucket = items[k]
        return cands[k], {"idx": idx, "bucket": bucket, "reward": rewards[k], "terminal": term[k]}