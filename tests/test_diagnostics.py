"""
test_diagnostics.py - checks the line-clear / stack-height statistics.

Run from the project root:  python -m tests.test_diagnostics
"""
import numpy as np

from agents import GreedyAgent, RandomAgent
from benchmark import run, format_result
from tetris import game, sim


def test_known_clear():
    """A hand-built double that also clears the board (perfect clear): attack 1 + 10."""
    p = game.Player(np.random.default_rng(0))
    vis = np.zeros((20, 10), dtype=bool)
    vis[18:20, 2:] = True                         # two rows full except columns 0-1
    p.occ = sim.from_visible(vis)
    p.current = "O"
    c = next(c for c in p.candidates() if c.piece == "O" and c.result.lines == 2)
    assert c.result.perfect_clear
    p.apply(c)
    s = p.stats()
    assert s["lines"] == 2 and s["clears"] == {1: 0, 2: 1, 3: 0, 4: 0}, s
    assert s["pcs"] == 1 and s["spins"] == 0 and s["attack"] == 11, s
    assert s["height_sum"] == 0 and s["peak_height"] == 0 and s["final_height"] == 0, s


def test_height_tracking():
    p = game.Player(np.random.default_rng(1))
    c = next(c for c in p.candidates() if c.result.lines == 0)
    p.apply(c)
    s = p.stats()
    assert s["height_sum"] == s["peak_height"] == p.max_height() > 0, s


def test_match_stats_consistent():
    r = game.play_match(GreedyAgent(), RandomAgent(0), seed=4, max_pieces=80)
    for i, s in enumerate(r["stats"]):
        assert s["pieces"] == r["pieces"][i] and s["attack"] == r["attack"][i]
        assert sum(k * v for k, v in s["clears"].items()) == s["lines"]
        assert 0 <= s["height_sum"] <= 20 * s["pieces"]
        assert s["peak_height"] * s["pieces"] >= s["height_sum"]


def test_benchmark_summary():
    res = run(GreedyAgent(), RandomAgent(1), games=4, max_pieces=60)
    d = res["diagnostics"]
    assert set(d) == {"agent", "opponent"}
    a = d["agent"]
    assert abs(a["attack_per_piece"] - res["attack_per_piece"]) < 1e-12
    assert 0 <= a["avg_stack_height"] <= 20 and a["peak_stack_height_mean"] >= a["avg_stack_height"]
    # lines per piece must equal the clears-by-size breakdown
    per100 = a["clears_per_100_pieces"]
    lines = sum(k * per100[n] for k, n in zip((1, 2, 3, 4), ("single", "double", "triple", "quad"))) / 100
    assert abs(lines - a["lines_per_piece"]) < 1e-9, (lines, a["lines_per_piece"])
    text = format_result(res)
    assert "lines cleared per piece" in text and "avg stack height" in text
    print(text)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)