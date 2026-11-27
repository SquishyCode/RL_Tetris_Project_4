"""
benchmark.py - head-to-head evaluation. Seats alternate every game to cancel first-move bias.

Reports per agent A (the NNUE checkpoint): win rate over N games, attack per piece, pieces survived,
plus diagnostics for both A and its opponent: lines cleared per piece, average and peak stack height,
and line clears by size (per 100 pieces).

With --run, the model is runs/<run>/model.pt (or the snapshot model_itNNNNN.pt with --iter N, see
train.py --save-every) and each result is appended to that run's eval.jsonl.

Usage:
    python benchmark.py --run runs/20261124_1530_run1 --opponent greedy --games 40
    python benchmark.py --run runs/<run> --iter 500 --opponent greedy --games 100     # a saved snapshot
    python benchmark.py --ckpt some.pt --opponent random --games 40
    python benchmark.py --run runs/new --opponent ckpt --opp-run runs/old --games 40
"""
import argparse

import numpy as np

from tetris import game
from agents import GreedyAgent, NNUEAgent, RandomAgent
from runlog import log_eval


NAMES = {1: "single", 2: "double", 3: "triple", 4: "quad"}


class _Agg:
    """Sums per-game player stats over many games."""

    def __init__(self):
        self.pieces = self.lines = self.attack = self.height_sum = self.spins = self.pcs = 0
        self.clears = {1: 0, 2: 0, 3: 0, 4: 0}
        self.peaks, self.finals = [], []

    def add(self, st):
        self.pieces += st["pieces"]; self.lines += st["lines"]; self.attack += st["attack"]
        self.height_sum += st["height_sum"]; self.spins += st["spins"]; self.pcs += st["pcs"]
        for k in self.clears:
            self.clears[k] += st["clears"][k]
        self.peaks.append(st["peak_height"]); self.finals.append(st["final_height"])

    def summary(self):
        n = max(self.pieces, 1)
        return {"attack_per_piece": self.attack / n,
                "lines_per_piece": self.lines / n,
                "avg_stack_height": self.height_sum / n,
                "peak_stack_height_mean": float(np.mean(self.peaks)),
                "final_stack_height_mean": float(np.mean(self.finals)),
                "clears_per_100_pieces": {NAMES[k]: 100 * v / n for k, v in self.clears.items()},
                "spin_clears_per_100_pieces": 100 * self.spins / n,
                "perfect_clears": self.pcs}


def run(agent_a, agent_b, games: int, max_pieces: int = 300):
    wins = draws = 0
    atk = pcs = 0
    survived = []
    agg_a, agg_b = _Agg(), _Agg()
    for g in range(games):
        a_first = g % 2 == 0
        a0, a1 = (agent_a, agent_b) if a_first else (agent_b, agent_a)
        r = game.play_match(a0, a1, seed=1000 + g, max_pieces=max_pieces)
        ia = 0 if a_first else 1
        w = r["winner"] * (1 if a_first else -1)
        wins += w == 1
        draws += w == 0
        atk += r["attack"][ia]
        pcs += r["pieces"][ia]
        survived.append(r["pieces"][ia])
        agg_a.add(r["stats"][ia])
        agg_b.add(r["stats"][1 - ia])
    return {"games": games, "win_rate": wins / games, "draw_rate": draws / games,
            "attack_per_piece": atk / max(pcs, 1), "pieces_survived_mean": float(np.mean(survived)),
            "diagnostics": {"agent": agg_a.summary(), "opponent": agg_b.summary()}}


def format_result(res: dict) -> str:
    lines = [f"games {res['games']} | win rate {res['win_rate']:.3f} | draw rate {res['draw_rate']:.3f} | "
             f"pieces survived {res['pieces_survived_mean']:.1f}"]
    d = res.get("diagnostics")
    if d:
        a, b = d["agent"], d["opponent"]
        row = lambda name, f: f"  {name:<28}{f(a):>10}{f(b):>10}"
        lines += ["", f"  {'':<28}{'agent':>10}{'opponent':>10}",
                  row("attack per piece", lambda x: f"{x['attack_per_piece']:.3f}"),
                  row("lines cleared per piece", lambda x: f"{x['lines_per_piece']:.3f}"),
                  row("avg stack height", lambda x: f"{x['avg_stack_height']:.1f}"),
                  row("peak stack height (mean)", lambda x: f"{x['peak_stack_height_mean']:.1f}"),
                  row("final stack height (mean)", lambda x: f"{x['final_stack_height_mean']:.1f}")]
        for name in NAMES.values():
            lines.append(row(f"{name} clears / 100 pieces", lambda x, n=name: f"{x['clears_per_100_pieces'][n]:.1f}"))
        lines.append(row("spin clears / 100 pieces", lambda x: f"{x['spin_clears_per_100_pieces']:.1f}"))
        lines.append(row("perfect clears (total)", lambda x: f"{x['perfect_clears']}"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run folder; uses <run>/model.pt and logs to <run>/eval.jsonl")
    ap.add_argument("--ckpt", default=None, help="checkpoint file (alternative to --run)")
    ap.add_argument("--opponent", choices=["random", "greedy", "ckpt"], default="greedy")
    ap.add_argument("--iter", type=int, default=None, help="use the snapshot model_itNNNNN.pt of --run")
    ap.add_argument("--opp-run", default=None)
    ap.add_argument("--opp-iter", type=int, default=None, help="snapshot iteration for --opp-run")
    ap.add_argument("--opp-ckpt", default=None)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--max-pieces", type=int, default=300)
    a = ap.parse_args()
    if not (a.run or a.ckpt):
        ap.error("give --run or --ckpt")
    from pathlib import Path
    from nnue.model import load
    def model_path(run, it):
        d = Path(run)
        if it is None:
            return str(d / "model.pt")
        p = d / f"model_it{it:05d}.pt"
        if not p.exists():
            have = sorted(x.name for x in d.glob("model_it*.pt"))
            ap.error(f"no snapshot {p.name} in {d}; available: {', '.join(have) or 'none (train with --save-every)'}")
        return str(p)

    if a.iter is not None and not a.run:
        ap.error("--iter needs --run")
    ckpt = a.ckpt or model_path(a.run, a.iter)
    opp_ckpt = a.opp_ckpt or (model_path(a.opp_run, a.opp_iter) if a.opp_run else None)
    if a.opponent == "ckpt" and not opp_ckpt:
        ap.error("--opponent ckpt needs --opp-run or --opp-ckpt")
    A = NNUEAgent(load(ckpt))
    print(f"model shaping: {A.shaping.mode} (lam {A.shaping.lam}), gamma {A.gamma}")
    B = {"random": lambda: RandomAgent(1), "greedy": GreedyAgent,
         "ckpt": lambda: NNUEAgent(load(opp_ckpt))}[a.opponent]()
    result = run(A, B, a.games, a.max_pieces)
    print(format_result(result))
    if a.run:
        log_eval(a.run, {"model": ckpt, "iteration": a.iter, "opponent": a.opponent, "opponent_model": opp_ckpt,
                         "max_pieces": a.max_pieces, "shaping": A.shaping.to_dict(),
                         "gamma": A.gamma, **result})
        print(f"logged to {Path(a.run) / 'eval.jsonl'}")


if __name__ == "__main__":
    main()