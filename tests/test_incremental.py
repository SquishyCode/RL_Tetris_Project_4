"""
test_incremental.py - checks incremental NNUE inference against from-scratch evaluation.

  1. Accumulator error: incremental vs full accumulators over every candidate of real decisions.
  2. Same decisions: an agent in 'incremental' mode and one in 'full' mode play identical games.
  3. Cost: average features changed per candidate vs active features, and wall time.
  4. If torch is installed: numpy forward pass vs the torch NNUE (random init) on the same inputs.

Usage: python -m tests.test_incremental [--games 3] [--pieces 60]
"""
import argparse
import time

import numpy as np

from tetris import game
from agents import GreedyAgent, NNUEAgent
from tetris.features_versus import N_FEAT_V, encode
from nnue.infer import NNUEInfer


class Probe(NNUEAgent):
    """Incremental agent that also records max |incremental - full| accumulator error."""
    max_err = 0.0

    def choose(self, me, opp, cands):
        net, opp_h = self.net, opp.max_height()
        p_idx, _ = encode(me.occ[20:40, 1:11], me.hold, me.queue, me.b2b, me.combo, me.pending, opp_h)
        p_acc = net.full(p_idx)
        for c in cands:
            out = me.preview(c)
            hold, kq = me.afterstate_info(c)
            idx, _ = encode(c.result.occ[20:40, 1:11], hold, kq, out.b2b, out.combo, out.new_pending, opp_h)
            inc, _ = net.update(p_acc, p_idx, idx)
            Probe.max_err = max(Probe.max_err, float(np.abs(inc - net.full(idx)).max()))
        return super().choose(me, opp, cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--pieces", type=int, default=60)
    a = ap.parse_args()
    net = NNUEInfer.random(N_FEAT_V, seed=0)

    # 1 + 2: errors and identical play
    same = total = 0
    for g in range(a.games):
        inc = Probe(net, eps=0.1, seed=g)
        full = NNUEAgent(net, eps=0.1, seed=g, mode="full")
        r1 = game.play_match(inc, GreedyAgent(), seed=g, max_pieces=a.pieces)
        r2 = game.play_match(full, GreedyAgent(), seed=g, max_pieces=a.pieces)
        for x, y in zip(r1["traj"][0], r2["traj"][0]):
            total += 1
            same += bool(np.array_equal(x["idx"], y["idx"]))
    print(f"max |incremental - full| accumulator error: {Probe.max_err:.2e}")
    print(f"identical decisions, incremental vs full: {same}/{total}")

    # 3: cost
    stats, times = {}, {}
    for mode in ("incremental", "full"):
        ag = NNUEAgent(net, eps=0.0, seed=0, mode=mode)
        t = time.perf_counter()
        for g in range(a.games):
            game.play_match(ag, GreedyAgent(), seed=g, max_pieces=a.pieces)
        times[mode] = time.perf_counter() - t
        stats[mode] = ag
    ag = stats["incremental"]
    print(f"per candidate: {ag.n_active / ag.n_cands:.1f} active features, "
          f"{ag.n_diff / ag.n_cands:.1f} changed vs parent "
          f"({ag.n_diff / ag.n_active:.0%} of the work)")
    print(f"wall time (whole match incl. move generation): incremental {times['incremental']:.2f}s, "
          f"full {times['full']:.2f}s")

    # 4: torch cross-check
    try:
        import torch
        from nnue.model import NNUE, collate
    except ImportError:
        print("torch not installed: skipped numpy-vs-torch check")
        return
    tnet = NNUE()
    npnet = NNUEInfer.from_torch(tnet)
    rng = np.random.default_rng(0)
    items = [(np.sort(rng.choice(N_FEAT_V, 50, replace=False)).astype(np.int64), int(rng.integers(8)))
             for _ in range(64)]
    with torch.no_grad():
        tv = tnet(*collate(items)).numpy()
    nv = npnet.head(np.stack([npnet.full(i) for i, _ in items]), np.array([b for _, b in items]))
    print(f"numpy vs torch forward, max abs diff: {np.abs(tv - nv).max():.2e}")


if __name__ == "__main__":
    main()
