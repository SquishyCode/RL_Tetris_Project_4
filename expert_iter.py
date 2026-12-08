#!/usr/bin/env python3
"""
expert_iter.py - improve the pretrained NNUE with search, without TD's chosen-move-only drift.


Loop (each round):
  1. Self-play: both seats play with SearchAgent(NNUE evaluator) in parallel worker processes.
     At every decision, for EVERY candidate placement i the search gives S_i = r_i + gamma * U_i,
     where U_i is an improved value of that afterstate (best leaf found under it). Candidates the
     search did not expand keep their 1-ply value, so their target equals the current prediction.
  2. Targets: y_i = clip(U_i - PHI_i), the network's V' = V - PHI (PHI = 0 without shaping).
  3. Train: regress the network on these targets for all candidates, mixed with the teacher
     data from pretrain.py (anchor), so the ranking of bad moves is kept.
Per-round log lines use train.py's format, so analyze_runs.py works on them.

Usage:
  python expert_iter.py --init runs/pretrain/pretrained.pt --teacher-data runs/pretrain/data.npz \\
      --name ei_s1 --rounds 20 --games 16 --workers 8
  smoke test: ... --rounds 1 --games 2 --workers 1 --max-pieces 15 --steps 5
"""
import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

CLIP = 1.5


# ---------------------------------------------------------------- targets (numpy only)
def decision_rows(lr, gamma, keep_neutral, rng, clip=CLIP):
    """One decision's SearchAgent.last_root -> training rows [(idx, bucket, target)], n_expanded."""
    S, r, snap, term = lr["S"], lr["rewards"], lr["snap"], lr["term"]
    items, phi = snap["items"], snap["phi"]
    exp = set(lr["expanded"])
    ok = [i for i in range(len(S)) if not term[i]]
    changed = [i for i in ok if i in exp]
    neutral = [i for i in ok if i not in exp]
    if keep_neutral and len(neutral) > keep_neutral:
        neutral = [neutral[j] for j in rng.choice(len(neutral), keep_neutral, replace=False)]
    rows = []
    for i in changed + neutral:
        u = (S[i] - r[i]) / gamma                       # improved afterstate value
        y = float(np.clip(u - phi[i], -clip, clip))     # network predicts V' = V - PHI
        idx, bucket = items[i]
        rows.append((np.asarray(idx, dtype=np.int32), int(bucket), y))
    return rows, len(changed)


def pack_rows(rows):
    lens = np.array([len(r[0]) for r in rows], dtype=np.int64)
    return {"flat": np.concatenate([r[0] for r in rows]).astype(np.int32),
            "offsets": np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
            "bucket": np.array([r[1] for r in rows], dtype=np.int16),
            "y": np.array([r[2] for r in rows], dtype=np.float32)}


def merge(datasets):
    flat = np.concatenate([d["flat"] for d in datasets])
    lens = np.concatenate([np.diff(d["offsets"]) for d in datasets])
    return {"flat": flat, "offsets": np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
            "bucket": np.concatenate([d["bucket"] for d in datasets]),
            "y": np.concatenate([d["y"] for d in datasets])}


# ---------------------------------------------------------------- self-play worker
def _selfplay(job):
    model_path, seed0, n_games, depth, beam, eps, max_pieces, keep_neutral = job
    from tetris import game
    from agents import NNUEAgent
    from nnue.model import load
    from search import NNUEEvaluator, SearchAgent

    net = load(model_path)

    class Rec(SearchAgent):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.rows, self.n_dec, self.n_dis, self.n_changed = [], 0, 0, 0

        def choose(self, me, opp, cands):
            cand, info = super().choose(me, opp, cands)
            lr = self.last_root
            if lr is not None:
                rows, nch = decision_rows(lr, self.ev.gamma, keep_neutral, self.rng)
                self.rows += rows
                self.n_dec += 1
                self.n_changed += nch
                self.n_dis += int(np.argmax(lr["s0"]) != lr["chosen"])   # search disagrees with 1-ply
            return cand, info

    rows, agg = [], dict(dec=0, dis=0, changed=0, pieces=0, lines=0, attack=0, height_sum=0, draws=0, games=n_games)
    for g in range(n_games):
        seed = seed0 + g
        ag = [Rec(evaluator=NNUEEvaluator(NNUEAgent(net, eps=0.0, seed=2 * seed + k)),
                  depth=depth, beam=beam, eps=eps, seed=2 * seed + k) for k in (0, 1)]
        res = game.play_match(ag[0], ag[1], seed=seed, max_pieces=max_pieces)
        for k in (0, 1):
            rows += ag[k].rows
            agg["dec"] += ag[k].n_dec
            agg["dis"] += ag[k].n_dis
            agg["changed"] += ag[k].n_changed
            st = res["stats"][k]
            agg["pieces"] += st["pieces"]
            agg["lines"] += st["lines"]
            agg["attack"] += st["attack"]
            agg["height_sum"] += st["height_sum"]
        agg["draws"] += int(res["winner"] == 0)
    return rows, agg


# ---------------------------------------------------------------- training
def sample_batch(d, ids):
    flat, off, bucket = d["flat"], d["offsets"], d["bucket"]
    return [(flat[off[i]:off[i + 1]], int(bucket[i])) for i in ids]


def train_round(net, opt, expert, teacher_ds, steps, batch, tw, rng):
    import torch
    import torch.nn.functional as F
    from nnue.model import collate
    first = last = None
    for s in range(steps):
        ids = rng.integers(len(expert["y"]), size=batch)
        loss = F.smooth_l1_loss(net(*collate(sample_batch(expert, ids))), torch.from_numpy(expert["y"][ids]))
        if teacher_ds is not None and tw > 0:
            tid = rng.integers(len(teacher_ds["y"]), size=batch)
            loss = loss + tw * F.smooth_l1_loss(net(*collate(sample_batch(teacher_ds, tid))),
                                                torch.from_numpy(teacher_ds["y"][tid]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if s == 0:
            first = loss.item()
        last = loss.item()
    return first, last


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--init", required=True, help="pretrained checkpoint (.pt)")
    ap.add_argument("--teacher-data", default="", help="data.npz from pretrain.py (anchor)")
    ap.add_argument("--teacher-weight", type=float, default=0.5)
    ap.add_argument("--name", default="ei")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--games", type=int, default=16, help="self-play matches per round")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--eps", type=float, default=0.05, help="random-move rate in self-play")
    ap.add_argument("--max-pieces", type=int, default=100)
    ap.add_argument("--keep-neutral", type=int, default=8, help="unexpanded candidates kept per decision")
    ap.add_argument("--keep-rounds", type=int, default=2, help="rounds of self-play data kept for training")
    ap.add_argument("--steps", type=int, default=300, help="gradient steps per round")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=1)
    a = ap.parse_args()

    import torch
    from nnue.model import load, save
    from teacher import make_labels

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net = load(a.init)
    meta = dict(getattr(net, "meta", {}) or {})
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)

    teacher_ds = None
    if a.teacher_data:
        d = dict(np.load(a.teacher_data))
        pm = meta.get("pretrain", {})
        y, _, _ = make_labels(d["h"], d["phi"], pm.get("label_mu"), pm.get("label_sd"))
        teacher_ds = {"flat": d["flat"], "offsets": d["offsets"], "bucket": d["bucket"], "y": y}
        print(f"teacher anchor: {len(y)} labelled candidates", flush=True)

    out = Path(a.runs_dir) / f"{time.strftime('%Y%m%d_%H%M')}_{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    model_path = str(out / "model.pt")
    print(f"run folder: {out}", flush=True)
    pool = mp.get_context("spawn").Pool(a.workers) if a.workers > 1 else None
    kept = []
    seed_base = a.seed * 1_000_000

    try:
        for rnd in range(1, a.rounds + 1):
            t0 = time.time()
            meta["expert_iter"] = {"round": rnd, "depth": a.depth, "beam": a.beam}
            save(net, model_path, meta)                      # workers load this
            per = int(np.ceil(a.games / a.workers))
            jobs = [(model_path, seed_base + rnd * 10_000 + w * 100, per, a.depth, a.beam, a.eps,
                     a.max_pieces, a.keep_neutral) for w in range(a.workers)]
            results = pool.map(_selfplay, jobs) if pool else [_selfplay(jobs[0])]
            rows = [r for rs, _ in results for r in rs]
            agg = {k: sum(g[k] for _, g in results) for k in results[0][1]}
            if not rows:
                print("no training rows this round", flush=True)
                continue
            kept = (kept + [pack_rows(rows)])[-a.keep_rounds:]
            expert = merge(kept)
            l0, l1 = train_round(net, opt, expert, teacher_ds, a.steps, a.batch, a.teacher_weight, rng)
            save(net, model_path, meta)
            if a.save_every and rnd % a.save_every == 0:
                save(net, str(out / f"model_r{rnd:03d}.pt"), meta)
            P = max(agg["pieces"], 1)
            print(f"iter {rnd:3d} | pieces {agg['pieces']:5d} | attack/piece {agg['attack'] / P:.3f} | "
                  f"lines/piece {agg['lines'] / P:.3f} | height {agg['height_sum'] / P:.1f} | "
                  f"timeouts {agg['draws']}/{agg['games']} | buf {len(expert['y']):6d} | loss {l1:.4f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
            print(f"   expert: decisions {agg['dec']} | search != 1-ply choice {agg['dis'] / max(agg['dec'], 1):.1%} | "
                  f"expanded candidates/decision {agg['changed'] / max(agg['dec'], 1):.1f} | "
                  f"loss {l0:.4f} -> {l1:.4f}", flush=True)
    finally:
        if pool:
            pool.close()
        print(f"checkpoint: {model_path}", flush=True)


if __name__ == "__main__":
    main()
