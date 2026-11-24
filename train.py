"""
train.py - afterstate TD(0) learning with an NNUE value network, trained by versus self-play.

Target for the afterstate chosen at step t of a game:
    y_t = r_{t+1} + gamma * V_target(afterstate_{t+1})      (non-final step)
    y_T = outcome in {+1 win, 0 draw/timeout, -1 loss}      (final step)
where r is agents.REWARD_SCALE * (attack - garbage taken). Both seats share one network.

Each run gets its own folder under runs/ (config.json, metrics.csv, model.pt) via runlog.py.

Usage:  python train.py --name run1 --iters 50 --matches 4 --steps 200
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
from nnue.model import NNUE, collate, load, save


def transitions_from_match(res, gamma_unused=None):
    """Turn a finished match into (idx, bucket, reward_next, next_idx, next_bucket, done, outcome)."""
    out = []
    for seat in (0, 1):
        traj = res["traj"][seat]
        outcome = float(res["winner"]) * (1 if seat == 0 else -1)
        for t, info in enumerate(traj):
            if t + 1 < len(traj):
                n = traj[t + 1]
                out.append((info["idx"], info["bucket"], n["reward"], n["idx"], n["bucket"], False, 0.0))
            else:
                out.append((info["idx"], info["bucket"], 0.0, info["idx"], info["bucket"], True, outcome))
    return out


def train_steps(net, target, opt, buf, steps, batch, gamma):
    losses = []
    for _ in range(steps):
        ids = np.random.randint(len(buf), size=min(batch, len(buf)))
        b = [buf[i] for i in ids]
        x = collate([(t[0], t[1]) for t in b])
        nx = collate([(t[3], t[4]) for t in b])
        r = torch.tensor([t[2] for t in b])
        done = torch.tensor([t[5] for t in b])
        outcome = torch.tensor([t[6] for t in b])
        with torch.no_grad():
            y = torch.where(done, outcome, r + gamma * target(*nx))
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
    ap.add_argument("--eps", type=float, default=0.1, help="epsilon-greedy exploration")
    ap.add_argument("--target-sync", type=int, default=5, help="iterations between target syncs")
    ap.add_argument("--buffer", type=int, default=200_000)
    ap.add_argument("--init", default=None, help="resume from a checkpoint (.pt)")
    ap.add_argument("--out", default=None, help="optional extra copy of the final checkpoint")
    a = ap.parse_args()

    net = load(a.init) if a.init else NNUE()
    target = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    buf = deque(maxlen=a.buffer)

    config = {**vars(a), "network": net.cfg, "reward_scale": agents.REWARD_SCALE}
    log = RunLog(a.name, config, a.runs_dir)
    print(f"run folder: {log.dir}", flush=True)

    seed = 0
    status = "completed"
    try:
        for it in range(1, a.iters + 1):
            t0 = time.time()
            stats = []
            for _ in range(a.matches):
                seed += 1
                ag = [NNUEAgent(net, a.eps, seed=2 * seed), NNUEAgent(net, a.eps, seed=2 * seed + 1)]
                res = game.play_match(ag[0], ag[1], seed=seed, max_pieces=a.max_pieces)
                buf.extend(transitions_from_match(res))
                stats.append((res["pieces"][0] + res["pieces"][1], sum(res["attack"]), res["winner"] == 0))
            loss = train_steps(net, target, opt, buf, a.steps, a.batch, a.gamma)
            if it % a.target_sync == 0:
                target.load_state_dict(net.state_dict())
            pcs = sum(s[0] for s in stats)
            app = sum(s[1] for s in stats) / max(pcs, 1)
            timeouts = sum(s[2] for s in stats)
            secs = time.time() - t0
            print(f"iter {it:3d} | pieces {pcs:5d} | attack/piece {app:.3f} | timeouts {timeouts}/{a.matches} "
                  f"| buf {len(buf):6d} | loss {loss:.4f} | {secs:.0f}s", flush=True)
            save(net, log.model_path)
            log.log_iter(**{"iter": it, "loss": round(loss, 5), "pieces": pcs,
                            "attack_per_piece": round(app, 4), "timeouts": timeouts,
                            "matches": a.matches, "buffer": len(buf), "seconds": round(secs, 1)})
    except KeyboardInterrupt:
        status = "interrupted"
        print("interrupted; saving what we have", flush=True)
    finally:
        log.finish(status)
        if a.out and log.iters_done:
            save(net, a.out)
        print(f"checkpoint: {log.model_path}", flush=True)


if __name__ == "__main__":
    main()