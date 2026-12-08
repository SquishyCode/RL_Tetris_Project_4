#!/usr/bin/env python3
"""
eval_agents.py - measure how well agents actually play, the same way for every agent.

Agents (any number):
  random | greedy | heuristic          built-ins (greedy = agents.GreedyAgent)
  label=path/to/model.pt               NNUE checkpoint, played greedily (epsilon = 0)
  path/to/model.pt                     same, labelled by its folder name
  label=search:path/to/model.pt        beam search (see --depth/--beam) with that NNUE as evaluator
  search:heuristic                     beam search with the teacher heuristic as evaluator

Default: every agent plays the reference (--vs, default heuristic) as both seats, so seat order
cancels out. --round-robin plays every ordered pair instead. Matches run in parallel.

Per agent it reports: score (W + draw/2)/games, pieces per game, lines/piece, attack/piece,
average stack height, 4-line clears per 100 pieces. Lines/piece near 0.4 means the agent clears
nearly everything it places; the training-log agents were around 0.03.

Usage:
  python eval_agents.py random greedy heuristic base=runs/x_baseline_s1/model.pt \\
         A=runs/x_shapeA_s1/model.pt --games 10 --workers 4 --csv eval.csv
"""
import argparse
import csv
import itertools
import math
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path

_NETS = {}


def split_spec(spec: str):
    if spec.startswith("search:") and "=" not in spec:
        inner = spec[len("search:"):]
        return "search-" + (Path(inner).parent.name or inner if inner != "heuristic" else "heuristic"), spec
    if "=" in spec:
        label, _, path = spec.partition("=")
        return label, path
    if spec.endswith(".pt"):
        return Path(spec).parent.name or Path(spec).stem, spec
    return spec, None


def make_agent(spec: str, seed: int, depth: int = 3, beam: int = 6):
    from agents import GreedyAgent, NNUEAgent, RandomAgent
    from teacher import HeuristicAgent
    label, path = split_spec(spec)
    if path is not None and path.startswith("search:"):
        from search import HeuristicEvaluator, NNUEEvaluator, SearchAgent
        inner = path[len("search:"):]
        if inner == "heuristic":
            ev = HeuristicEvaluator()
        else:
            if inner not in _NETS:
                from nnue.model import load
                _NETS[inner] = load(inner)
            ev = NNUEEvaluator(NNUEAgent(_NETS[inner], eps=0.0, seed=seed))
        return SearchAgent(ev, depth=depth, beam=beam, seed=seed)
    if path is None:
        return {"random": lambda: RandomAgent(seed), "greedy": GreedyAgent,
                "heuristic": lambda: HeuristicAgent(seed=seed)}[label]()
    if path not in _NETS:
        from nnue.model import load
        _NETS[path] = load(path)
    return NNUEAgent(_NETS[path], eps=0.0, seed=seed)


def play_job(job):
    spec0, spec1, seed, max_pieces, depth, beam = job
    from tetris import game
    res = game.play_match(make_agent(spec0, 2 * seed, depth, beam), make_agent(spec1, 2 * seed + 1, depth, beam),
                          seed=seed, max_pieces=max_pieces)
    recs = []
    for seat, (spec, opp) in enumerate(((spec0, spec1), (spec1, spec0))):
        st = res["stats"][seat]
        recs.append({"agent": split_spec(spec)[0], "opp": split_spec(opp)[0],
                     "outcome": res["winner"] * (1 if seat == 0 else -1),
                     "pieces": st["pieces"], "lines": st["lines"], "attack": st["attack"],
                     "height_sum": st["height_sum"], "peak": st["peak_height"],
                     "tetrises": st["clears"].get(4, 0)})
    return recs


def summarize(records):
    """records -> list of per-agent summary dicts """
    by = defaultdict(list)
    for r in records:
        by[r["agent"]].append(r)
    rows = []
    for name, rs in by.items():
        n = len(rs)
        w = sum(r["outcome"] == 1 for r in rs)
        d = sum(r["outcome"] == 0 for r in rs)
        pcs = max(sum(r["pieces"] for r in rs), 1)
        score = (w + 0.5 * d) / n
        rows.append({
            "agent": name, "games": n, "W": w, "D": d, "L": n - w - d,
            "score": score, "score_ci95": 1.96 * math.sqrt(max(score * (1 - score), 1e-9) / n),
            "pieces_per_game": pcs / n,
            "lines_per_piece": sum(r["lines"] for r in rs) / pcs,
            "attack_per_piece": sum(r["attack"] for r in rs) / pcs,
            "avg_height": sum(r["height_sum"] for r in rs) / pcs,
            "tetris_per_100": 100 * sum(r["tetrises"] for r in rs) / pcs,
        })
    return sorted(rows, key=lambda r: -r["score"])


def print_table(rows):
    cols = [("agent", "agent", "{}"), ("games", "games", "{}"), ("W-D-L", None, None),
            ("score", "score", "{:.2f}"), ("±95%", "score_ci95", "{:.2f}"),
            ("pieces/game", "pieces_per_game", "{:.1f}"), ("lines/piece", "lines_per_piece", "{:.3f}"),
            ("attack/piece", "attack_per_piece", "{:.3f}"), ("height", "avg_height", "{:.1f}"),
            ("4-lines/100", "tetris_per_100", "{:.1f}")]
    table = [[h for h, _, _ in cols]]
    for r in rows:
        table.append([f"{r['W']}-{r['D']}-{r['L']}" if k is None else f.format(r[k]) for _, k, f in cols])
    widths = [max(len(row[i]) for row in table) for i in range(len(cols))]
    for i, row in enumerate(table):
        print("  ".join(c.ljust(widths[j]) for j, c in enumerate(row)))
        if i == 0:
            print("-" * (sum(widths) + 2 * (len(widths) - 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--vs", default="heuristic", help="reference opponent spec")
    ap.add_argument("--round-robin", action="store_true")
    ap.add_argument("--games", type=int, default=10, help="games per seat assignment per pairing")
    ap.add_argument("--max-pieces", type=int, default=100)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--depth", type=int, default=3, help="search depth for search: agents")
    ap.add_argument("--beam", type=int, default=6, help="beam width for search: agents")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--csv", default="")
    a = ap.parse_args()

    if a.round_robin:
        pairs = list(itertools.permutations(a.agents, 2))
    else:
        pairs = [p for x in a.agents if split_spec(x)[0] != split_spec(a.vs)[0] for p in ((x, a.vs), (a.vs, x))]
        if not pairs:
            pairs = [(a.vs, a.vs)]
    jobs = [(p0, p1, a.seed + 1000 * k + g, a.max_pieces, a.depth, a.beam)
            for k, (p0, p1) in enumerate(pairs) for g in range(a.games)]
    print(f"{len(jobs)} matches, {a.workers} worker(s)", flush=True)
    if a.workers > 1:
        with mp.Pool(a.workers) as pool:
            out = pool.map(play_job, jobs, chunksize=1)
    else:
        out = [play_job(j) for j in jobs]
    rows = summarize([r for recs in out for r in recs])
    print()
    print_table(rows)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
