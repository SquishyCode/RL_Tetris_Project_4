"""
test_shaping.py - checks the shaping potentials (hand-computed values), the TD target algebra,
and that the agent, trainer data and checkpoints use shaping consistently.

Run from the project root:  python -m tests.test_shaping
"""
import numpy as np

from agents import NNUEAgent, GreedyAgent
from nnue.infer import NNUEInfer
from shaping import Shaping, potential
from targets import shaped_target, transitions_from_match
from tetris import game
from tetris.features_versus import N_FEAT_V

A, B = Shaping("A"), Shaping("B")


def close(name, got, want, tol=1e-9):
    assert abs(got - want) < tol, f"{name}: got {got}, expected {want}"


def board(rows_cols):
    vis = np.zeros((20, 10), dtype=bool)
    for r, c in rows_cols:
        vis[r, c] = True
    return vis


def test_potential_values():
    empty = board([])
    close("empty A", potential(empty, 0, 0, A), 0.0)
    close("none mode", potential(board([(18, 0)]), 3, 5, Shaping("none")), 0.0)
    close("b2b only", potential(empty, 4, 0, A), 0.3 * 0.2)
    close("b2b capped at 4", potential(empty, 9, 0, B), 0.3 * 0.2)
    # one block on a pedestal: column 0 has height 2 with 1 hole; bumpiness 2
    hole = board([(18, 0)])
    want = 0.3 * (-1.0 * (1 / 20) - 0.3 * (2 / 40))                    # -0.0195
    close("hole A", potential(hole, 0, 0, A), want)
    close("hole B", potential(hole, 0, 0, B), want)
    # a clean one-wide well in column 4: A punishes the 4+4 height steps, B does not
    well = board([(r, c) for r in range(16, 20) for c in range(10) if c != 4])
    close("well A", potential(well, 0, 0, A), 0.3 * (-0.3 * (8 / 40)))  # -0.018
    close("well B", potential(well, 0, 0, B), 0.0)
    # tall flat stack of height 15
    tall = board([(r, c) for r in range(5, 20) for c in range(10)])
    close("tall A", potential(tall, 0, 0, A), 0.3 * (-0.5 * 0.5))                       # -0.075
    close("tall B", potential(tall, 0, 0, B), 0.3 * (-0.5 * (3 / 8) ** 2))              # -0.02109375
    close("tall B, 5 pending", potential(tall, 0, 5, B), 0.3 * (-0.5 * 1.0))            # -0.15
    close("A ignores pending", potential(tall, 0, 5, A), potential(tall, 0, 0, A))


def test_target_algebra():
    """If V'(a) = V(a) - PHI(a) exactly, the shaped target must equal V(a_t) - PHI(a_t)."""
    rng = np.random.default_rng(0)
    for gamma in (1.0, 0.99, 0.9):
        for T in (1, 2, 7):
            r = rng.normal(size=T + 1)          # r[k] = reward of the move into a_k (k >= 1)
            phi = rng.normal(size=T + 1) * 0.1
            for phi_T in (phi[T], 0.0):         # surviving winner vs terminal (dying) afterstate
                phi[T] = phi_T
                o = float(rng.choice([-1.0, 0.0, 1.0]))
                G = np.zeros(T + 1)             # true values, G[T] = outcome
                G[T] = o
                for t in range(T - 1, -1, -1):
                    G[t] = r[t + 1] + gamma * G[t + 1]
                for t in range(T + 1):
                    if t == T:
                        y = shaped_target(0.0, phi[T], 0.0, 0.0, 1.0, o, gamma)
                    else:
                        y = shaped_target(r[t + 1], phi[t], phi[t + 1], G[t + 1] - phi[t + 1], 0.0, 0.0, gamma)
                    close(f"target gamma={gamma} T={T} t={t}", y, G[t] - phi[t], 1e-9)
    # with no shaping it is plain TD(0)
    close("plain TD", shaped_target(0.2, 0.0, 0.0, 0.5, 0.0, 0.0, 0.9), 0.2 + 0.9 * 0.5)
    close("plain terminal", shaped_target(0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.9), -1.0)


def _net(seed=0, meta=None):
    net = NNUEInfer.random(N_FEAT_V, seed=seed)
    net.meta = meta or {}
    return net


def test_agent_scores_and_info():
    net = _net()
    plain = NNUEAgent(net, shaping=Shaping("none"))
    for mode in ("A", "B"):
        shaped = NNUEAgent(net, shaping=Shaping(mode))

        class Spy:
            n = 0
            def choose(self, me, opp, cands):
                s0 = plain.score(me, opp, cands)[3]
                items, _, term, s1 = shaped.score(me, opp, cands)
                for k, c in enumerate(cands):
                    if term[k]:
                        close("terminal unchanged", s1[k], s0[k])
                    else:
                        out = me.preview(c)
                        phi = potential(c.result.occ[20:40, 1:11], out.b2b, out.new_pending, Shaping(mode))
                        close(f"score {mode}", s1[k] - s0[k], 0.99 * phi, 1e-9)
                Spy.n += 1
                cand, info = shaped.choose(me, opp, cands)
                assert "phi" in info and "reward" in info
                if info["terminal"]:
                    close("terminal phi is 0", info["phi"], 0.0)
                return cand, None
        game.play_match(Spy(), GreedyAgent(), seed=3, max_pieces=40)
        assert Spy.n > 10


def test_training_data():
    ag = [NNUEAgent(_net(1), eps=0.1, seed=s, shaping=B) for s in (0, 1)]
    res = game.play_match(ag[0], ag[1], seed=11, max_pieces=80)
    tr = transitions_from_match(res)
    n = len(res["traj"][0]) + len(res["traj"][1])
    assert len(tr) == n
    dones = [t for t in tr if t[5] == 1.0]
    assert len(dones) == 2, "one final entry per seat"
    outcomes = sorted(t[6] for t in dones)
    if res["winner"] != 0:
        assert outcomes == [-1.0, 1.0], outcomes
    for traj in res["traj"]:
        for info in traj:
            assert info["reward"] > -1.0, "terminal moves must not carry the -1 penalty as reward"
        if traj and traj[-1]["terminal"]:
            close("dying afterstate has phi 0", traj[-1]["phi"], 0.0)
    print(f"   {n} transitions from one match, winner {res['winner']}")


def test_checkpoint_metadata():
    meta = {"shaping": {"mode": "B", "lam": 0.2}, "gamma": 0.9}
    ag = NNUEAgent(_net(meta=meta))
    assert ag.shaping.mode == "B" and abs(ag.shaping.lam - 0.2) < 1e-12 and abs(ag.gamma - 0.9) < 1e-12
    old = NNUEAgent(_net())                       # checkpoint without metadata
    assert old.shaping.mode == "none" and abs(old.gamma - 0.99) < 1e-12
    explicit = NNUEAgent(_net(meta=meta), shaping=Shaping("A"), gamma=0.5)
    assert explicit.shaping.mode == "A" and explicit.gamma == 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
