#!/usr/bin/env python3
"""
pretrain.py - teach the NNUE to rank afterstates like a decent heuristic, BEFORE any RL.

Why: TD learning from scratch on a sparse attack/outcome reward does not discover stacking
(see the training logs). Here the network instead regresses a dense label.

How:
  1. A heuristic teacher (teacher.HeuristicAgent, epsilon-greedy for diversity) plays versus
     matches. At EVERY decision we encode ALL candidate afterstates (good and bad), exactly as
     agents.NNUEAgent does, and label each with the heuristic's board value squashed to (-1, 1)
     (minus the shaping potential, because the network predicts V' = V - PHI).
  2. The NNUE is trained to regress those labels. Reported per epoch on held-out decisions:
     label error and top-1 agreement = how often argmax of the network picks a candidate the
     teacher's board value rates best.
  3. The checkpoint is saved in train.py's format, so fine-tune with
         python train.py --init <this file> --lr 1e-4 ...

Usage:
  python pretrain.py --games 100 --workers 4 --out pretrained.pt
  python pretrain.py --load-data data.npz --epochs 10 --out pretrained.pt   # reuse generated data
"""
import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from teacher import HeuristicAgent, board_value, make_labels, pack, top1_and_regret


# ---------------------------------------------------------------- data generation
def _gen(job):
    seed0, n_games, eps, max_pieces, sh_dict, max_cands = job
    from tetris import game
    from tetris.features_versus import encode
    from shaping import Shaping, potential

    sh = Shaping.from_dict(sh_dict)

    class Recorder(HeuristicAgent):
        """Teacher that also records every candidate afterstate it was offered."""

        def __init__(self, **kw):
            super().__init__(**kw)
            self.decisions = []

        def choose(self, me, opp, cands):
            opp_h = opp.max_height()
            rows = []
            for c in cands:
                if c.result.topped_out:
                    continue
                out = me.preview(c)
                hold, kq = me.afterstate_info(c)
                vis = c.result.occ[20:40, 1:11]
                idx, bucket = encode(vis, hold, kq, out.b2b, out.combo, out.new_pending, opp_h)
                rows.append((np.asarray(idx, dtype=np.int32), int(bucket), board_value(vis),
                             potential(vis, out.b2b, out.new_pending, sh)))
            if max_cands and len(rows) > max_cands:
                rows.sort(key=lambda r: -r[2])
                keep, rest = rows[: max_cands // 2], rows[max_cands // 2:]
                pick = self.rng.choice(len(rest), size=max_cands - len(keep), replace=False)
                rows = keep + [rest[i] for i in pick]
            self.decisions.append(rows)
            return super().choose(me, opp, cands)

    out, pieces = [], 0
    for g in range(n_games):
        seed = seed0 + g
        ag = [Recorder(eps=eps, seed=2 * seed + k) for k in (0, 1)]
        res = game.play_match(ag[0], ag[1], seed=seed, max_pieces=max_pieces)
        pieces += sum(res["pieces"])
        for k in (0, 1):
            for d, rows in enumerate(ag[k].decisions):
                dec = (seed * 2 + k) * 10_000 + d
                out += [(*r, dec) for r in rows]
    return out, pieces


def generate(a):
    from shaping import Shaping
    sh = Shaping(mode=a.shaping, lam=a.shaping_lam).to_dict()
    per = int(np.ceil(a.games / a.workers))
    jobs = [(a.seed * 1_000_000 + w * 100_000, per, a.eps, a.max_pieces, sh, a.max_cands)
            for w in range(a.workers)]
    t0 = time.time()
    if a.workers > 1:
        with mp.Pool(a.workers) as pool:
            results = pool.map(_gen, jobs)
    else:
        results = [_gen(jobs[0])]
    rows = [r for rs, _ in results for r in rs]
    pieces = sum(p for _, p in results)
    print(f"generated {len(rows)} labelled candidates from {per * a.workers} games "
          f"({pieces} pieces) in {time.time() - t0:.0f}s", flush=True)
    return pack(rows)


# ---------------------------------------------------------------- training
def train_network(d, y, val_mask, a, meta):
    import torch
    import torch.nn.functional as F
    from nnue.model import NNUE, collate, save

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net = NNUE()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    tr, va = np.flatnonzero(~val_mask), np.flatnonzero(val_mask)
    steps = max(1, len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps * a.epochs, eta_min=a.lr * 0.05)
    flat, off, bucket = d["flat"], d["offsets"], d["bucket"]

    def items(ids):
        return [(flat[off[i]:off[i + 1]], int(bucket[i])) for i in ids]

    def predict(ids):
        out = []
        with torch.no_grad():
            for s in range(0, len(ids), 4096):
                out.append(net(*collate(items(ids[s:s + 4096]))).numpy())
        return np.concatenate(out)

    for ep in range(1, a.epochs + 1):
        perm, losses, t0 = rng.permutation(tr), [], time.time()
        for s in range(steps):
            b = perm[s * a.batch:(s + 1) * a.batch]
            loss = F.smooth_l1_loss(net(*collate(items(b))), torch.from_numpy(y[b]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        msg = f"epoch {ep:2d} | train loss {np.mean(losses):.4f}"
        if len(va):
            p = predict(va)
            top1, regret, rand = top1_and_regret(p, y[va], d["dec"][va])
            msg += (f" | val MAE {np.abs(p - y[va]).mean():.3f} | top-1 {top1:.1%} "
                    f"(random {rand:.1%}) | regret {regret:.3f}")
        print(msg + f" | {time.time() - t0:.0f}s", flush=True)
    save(net, a.out, meta)
    print(f"saved {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--games", type=int, default=100, help="teacher self-play matches")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--eps", type=float, default=0.1, help="teacher exploration (diversity)")
    ap.add_argument("--max-pieces", type=int, default=100)
    ap.add_argument("--max-cands", type=int, default=24, help="keep at most N candidates per decision (0 = all)")
    ap.add_argument("--shaping", choices=["none", "A", "B"], default="none")
    ap.add_argument("--shaping-lam", type=float, default=0.3)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-data", default="", help="cache the generated dataset (.npz)")
    ap.add_argument("--load-data", default="", help="reuse a cached dataset instead of generating")
    ap.add_argument("--out", default="pretrained.pt")
    a = ap.parse_args()

    if a.load_data:
        d = dict(np.load(a.load_data))
        print(f"loaded {len(d['bucket'])} samples from {a.load_data}")
    else:
        d = generate(a)
        if a.save_data:
            np.savez_compressed(a.save_data, **d)
            print(f"saved dataset to {a.save_data}")

    y, mu, sd = make_labels(d["h"], d["phi"])
    udec = np.unique(d["dec"])
    val_dec = set(np.random.default_rng(a.seed).choice(udec, size=int(len(udec) * a.val_frac),
                                                       replace=False).tolist())
    val_mask = np.array([x in val_dec for x in d["dec"]])
    n_act = np.diff(d["offsets"])
    print(f"samples {len(y)} | decisions {len(udec)} (val {len(val_dec)}) | candidates/decision "
          f"{len(y) / len(udec):.1f} | active features {n_act.mean():.1f} (max {n_act.max()}) | "
          f"label mean {y.mean():+.3f} std {y.std():.3f} | heuristic value mean {mu:.1f} sd {sd:.1f}")

    from shaping import Shaping
    meta = {"shaping": Shaping(mode=a.shaping, lam=a.shaping_lam).to_dict(), "gamma": a.gamma,
            "pretrain": {"teacher": "teacher.HeuristicAgent", "games": a.games, "eps": a.eps,
                         "label_mu": mu, "label_sd": sd}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    train_network(d, y, val_mask, a, meta)


if __name__ == "__main__":
    main()
