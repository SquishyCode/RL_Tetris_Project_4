"""
train.py - afterstate TD(0) learning with an NNUE value network, trained by versus self-play.

Targets (see targets.py), with PHI the shaping potential from shaping.py (0 when --shaping none):
    y_t = r_{t+1} - PHI_t + gamma * (PHI_{t+1} + V_target(afterstate_{t+1}))     (non-final step)
    y_T = outcome - PHI_T       outcome in {+1 win, 0 draw/timeout, -1 loss}     (final step)
where r is agents.REWARD_SCALE * (attack - garbage taken). Both seats share one network.

Each run gets its own folder under runs/ (config.json, metrics.csv, model.pt) via runlog.py.

Usage:  python train.py --name baseline --shaping none --iters 100 --matches 4 --steps 200
        python train.py --name shapeA --shaping A ...        python train.py --name shapeB --shaping B ...
"""
import argparse
import copy
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from tetris import game
import agents
from agents import NNUEAgent
from runlog import RunLog
from shaping import Shaping
from targets import shaped_target, transitions_from_match
from nnue.model import NNUE, collate, load, save


def train_steps(net, target, opt, buf, steps, batch, gamma):
    losses = []
    for _ in range(steps):
        ids = np.random.randint(len(buf), size=min(batch, len(buf)))
        b = [buf[i] for i in ids]
        x = collate([(t[0], t[1]) for t in b])
        nx = collate([(t[3], t[4]) for t in b])
        col = lambda k: torch.tensor([t[k] for t in b], dtype=torch.float32)
        with torch.no_grad():
            y = shaped_target(col(2), col(7), col(8), target(*nx), col(5), col(6), gamma)
        loss = F.smooth_l1_loss(net(*x), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run", help="run name; the folder is runs/<timestamp>_<name>")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--matches", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-pieces", type=int, default=150)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--shaping", choices=["none", "A", "B"], default="none",
                    help="reward shaping potential (see shaping.py)")
    ap.add_argument("--shaping-lam", type=float, default=0.3, help="shaping scale (lambda)")
    ap.add_argument("--eps", type=float, default=0.1, help="epsilon-greedy exploration")
    ap.add_argument("--target-sync", type=int, default=5, help="iterations between target syncs")
    ap.add_argument("--buffer", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0,
                    help="seeds network init, replay sampling and self-play games; use different values for repeat runs")
    ap.add_argument("--save-every", type=int, default=0,
                    help="also keep a snapshot model_itNNNNN.pt every N iterations (0 = only the latest model.pt)")
    ap.add_argument("--init", default=None, help="resume from a checkpoint (.pt)")
    ap.add_argument("--out", default=None, help="optional extra copy of the final checkpoint")
    a = ap.parse_args()

    torch.manual_seed(a.seed)          # network initialisation
    np.random.seed(a.seed)             # replay-buffer sampling in train_steps
    net = load(a.init) if a.init else NNUE()
    target = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    buf = deque(maxlen=a.buffer)

    shaping = Shaping(mode=a.shaping, lam=a.shaping_lam)
    meta = {"shaping": shaping.to_dict(), "gamma": a.gamma}
    config = {**vars(a), "network": net.cfg, "reward_scale": agents.REWARD_SCALE,
              "shaping_settings": shaping.to_dict()}
    log = RunLog(a.name, config, a.runs_dir)
    print(f"run folder: {log.dir}", flush=True)

    seed = a.seed * 1_000_000          # self-play game seeds: base + 1, 2, 3, ...
    status = "completed"
    try:
        for it in range(1, a.iters + 1):
            t0 = time.time()
            stats = []
            for _ in range(a.matches):
                seed += 1
                ag = [NNUEAgent(net, a.eps, seed=2 * seed + k, shaping=shaping, gamma=a.gamma) for k in (0, 1)]
                res = game.play_match(ag[0], ag[1], seed=seed, max_pieces=a.max_pieces)
                buf.extend(transitions_from_match(res))
                st = res["stats"]
                stats.append((res["pieces"][0] + res["pieces"][1], sum(res["attack"]), res["winner"] == 0,
                              st[0]["lines"] + st[1]["lines"], st[0]["height_sum"] + st[1]["height_sum"]))
            loss = train_steps(net, target, opt, buf, a.steps, a.batch, a.gamma)
            if it % a.target_sync == 0:
                target.load_state_dict(net.state_dict())
            pcs = sum(s[0] for s in stats)
            app = sum(s[1] for s in stats) / max(pcs, 1)
            timeouts = sum(s[2] for s in stats)
            lpp = sum(s[3] for s in stats) / max(pcs, 1)
            avg_h = sum(s[4] for s in stats) / max(pcs, 1)
            secs = time.time() - t0
            print(f"iter {it:3d} | pieces {pcs:5d} | attack/piece {app:.3f} | lines/piece {lpp:.3f} | height {avg_h:.1f} | timeouts {timeouts}/{a.matches} "
                  f"| buf {len(buf):6d} | loss {loss:.4f} | {secs:.0f}s", flush=True)
            save(net, log.model_path, meta)
            if a.save_every and it % a.save_every == 0:
                snap = log.dir / f"model_it{it:05d}.pt"
                save(net, str(snap), meta)
                print(f"snapshot: {snap}", flush=True)
            log.log_iter(**{"iter": it, "loss": round(loss, 5), "pieces": pcs,
                            "attack_per_piece": round(app, 4), "lines_per_piece": round(lpp, 4),
                            "avg_height": round(avg_h, 2), "timeouts": timeouts,
                            "matches": a.matches, "buffer": len(buf), "seconds": round(secs, 1)})
    except KeyboardInterrupt:
        status = "interrupted"
        print("interrupted; saving what we have", flush=True)
    finally:
        log.finish(status)
        if a.out and log.iters_done:
            save(net, a.out, meta)
        print(f"checkpoint: {log.model_path}", flush=True)


if __name__ == "__main__":
    main()