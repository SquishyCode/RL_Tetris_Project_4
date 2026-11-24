"""
benchmark.py - head-to-head evaluation. Seats alternate every game to cancel first-move bias.

Reports per agent A (the NNUE checkpoint): win rate over N games, attack per piece, pieces survived.

With --run, the model is runs/<run>/model.pt and each result is appended to that run's eval.jsonl.

Usage:
    python benchmark.py --run runs/20261124_1530_run1 --opponent greedy --games 40
    python benchmark.py --ckpt some.pt --opponent random --games 40
    python benchmark.py --run runs/new --opponent ckpt --opp-run runs/old --games 40
"""
import argparse

import numpy as np

from tetris import game
from agents import GreedyAgent, NNUEAgent, RandomAgent
from runlog import log_eval


def run(agent_a, agent_b, games: int, max_pieces: int = 300):
    wins = draws = 0
    atk = pcs = 0
    survived = []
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
    return {"games": games, "win_rate": wins / games, "draw_rate": draws / games,
            "attack_per_piece": atk / max(pcs, 1), "pieces_survived_mean": float(np.mean(survived))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run folder; uses <run>/model.pt and logs to <run>/eval.jsonl")
    ap.add_argument("--ckpt", default=None, help="checkpoint file (alternative to --run)")
    ap.add_argument("--opponent", choices=["random", "greedy", "ckpt"], default="greedy")
    ap.add_argument("--opp-run", default=None)
    ap.add_argument("--opp-ckpt", default=None)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--max-pieces", type=int, default=300)
    a = ap.parse_args()
    if not (a.run or a.ckpt):
        ap.error("give --run or --ckpt")
    from pathlib import Path
    from nnue.model import load
    ckpt = a.ckpt or str(Path(a.run) / "model.pt")
    opp_ckpt = a.opp_ckpt or (str(Path(a.opp_run) / "model.pt") if a.opp_run else None)
    if a.opponent == "ckpt" and not opp_ckpt:
        ap.error("--opponent ckpt needs --opp-run or --opp-ckpt")
    A = NNUEAgent(load(ckpt))
    B = {"random": lambda: RandomAgent(1), "greedy": GreedyAgent,
         "ckpt": lambda: NNUEAgent(load(opp_ckpt))}[a.opponent]()
    result = run(A, B, a.games, a.max_pieces)
    print(result)
    if a.run:
        log_eval(a.run, {"model": ckpt, "opponent": a.opponent, "opponent_model": opp_ckpt,
                         "max_pieces": a.max_pieces, **result})
        print(f"logged to {Path(a.run) / 'eval.jsonl'}")


if __name__ == "__main__":
    main()