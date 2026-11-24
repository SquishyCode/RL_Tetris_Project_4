#!/usr/bin/env python3
"""
End-to-end check of the pipeline the NNUE evaluator needs:

    real env state  ->  tetris_sim candidates (all afterstates incl. hold)
                    ->  nnue_features sparse inputs
                    ->  incremental accumulator update per candidate (vs full recompute)

The agent here is a simple heuristic that picks among OUR candidates and then plays the
choice in the REAL env, so every prediction (board, lines, B2B, combo) is checked against it.

Usage:  python demo_env_to_features.py ./Tetris-RL --steps 300 --seed 0
Run patch_tetris_rl.py on the repo first (hold swaps are broken in the original env).
"""
import argparse
import contextlib
import io
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ap = argparse.ArgumentParser()
ap.add_argument("repo", nargs="?", default="./Tetris-RL")
ap.add_argument("--steps", type=int, default=300, help="decisions to make")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.abspath(args.repo)
sys.path.insert(0, REPO)
os.chdir(REPO)

from tetris import sim  # noqa: E402
from tetris import features as nf  # noqa: E402
from tetris.gamemodes.tetris import TetrisMode  # noqa: E402

random.seed(args.seed)
quiet = io.StringIO()


def read_state(env) -> sim.State:
    all_p = env.current_bag + env.next_bag
    queue = all_p[env.current_bag_index: env.current_bag_index + 5]
    hold = None if env.hold_tetromino in ("", "E") else env.hold_tetromino
    return sim.State(env.board.matrix != "E", env.current_tetromino.name, queue, hold,
                     env.has_held, env.back_to_back, env.combo)


def heuristic(c: sim.Candidate) -> float:
    v = sim.visible(c.result.occ)
    h = nf.column_heights(v)
    holes = int((h - v.sum(axis=0)).sum())
    bump = int(np.abs(np.diff(h)).sum())
    return -0.51 * h.sum() - 0.36 * holes - 0.18 * bump + 0.76 * c.result.lines + 1.0 * c.attack


def main():
    acc = nf.Accumulator(64, args.seed)
    c = Counter()
    churn = defaultdict(list)
    active, n_cands, max_err = [], [], 0.0
    with contextlib.redirect_stdout(quiet):
        env = TetrisMode()
        env.reset()

    for _ in range(args.steps):
        if not env.moves:
            with contextlib.redirect_stdout(quiet):
                env.reset()
            continue
        st = read_state(env)
        cands = sim.candidates(st)
        if not cands:
            with contextlib.redirect_stdout(quiet):
                env.reset()
            continue
        n_cands.append(len(cands))
        c["decisions"] += 1
        c["decisions_with_hold_options"] += int(any(x.used_hold for x in cands))

        parent = nf.afterstate_features(sim.visible(st.occ), st.hold, st.queue, st.b2b, st.combo)
        parent_acc = acc.full(parent)
        feats = []
        for x in cands:
            hold_after = st.current if x.used_hold else st.hold
            queue_after = st.queue[1:] if (x.used_hold and st.hold is None) else st.queue
            f = nf.afterstate_features(sim.visible(x.result.occ), hold_after, queue_after,
                                       x.b2b, x.combo)
            feats.append(f)
            new_acc, ch = acc.update(parent_acc, parent, f)
            max_err = max(max_err, float(np.abs(new_acc - acc.full(f)).max()))
            churn[min(x.result.lines, 4)].append(ch)
            active.append(len(f))

        best = max(range(len(cands)), key=lambda i: heuristic(cands[i]))
        x = cands[best]

        # ---- play it in the real env and compare against our prediction
        before_b2b, before_combo = env.back_to_back, env.combo
        with contextlib.redirect_stdout(quiet):
            if x.used_hold:
                env.step((0, 0, 4))
                c["hold_moves_played"] += 1
            pose = None
            if env.current_tetromino.name == x.piece:
                pose = next((m[-1] for m in env.moves
                             if sim.abs_cells(x.piece, m[-1]) == x.placement.cells), None)
            if pose is None:
                c["could_not_play_choice"] += 1
                env.reset()
                continue
            state, info, _, _, done = env.step(pose)
        c["played"] += 1
        c["lines_%d" % x.result.lines] += 1
        if x.result.lines != info[0]:
            c["lines_mismatch"] += 1
        if x.result.topped_out != bool(done):
            c["done_mismatch"] += 1
        if not done:
            if not np.array_equal(sim.visible(x.result.occ), state[:, :, 0] > 0.5):
                c["board_mismatch"] += 1
            if not x.result.tspin:
                if bool(info[1]) != x.b2b or info[4] != (x.combo if x.result.lines else 0):
                    c["b2b_combo_mismatch"] += 1
            else:
                c["tspin_choices_not_credited_by_env"] += 1

    a = np.array(active)
    print(f"decisions: {c['decisions']}, with a hold option: {c['decisions_with_hold_options']}, "
          f"hold moves played: {c['hold_moves_played']}, choices played in env: {c['played']}")
    print(f"candidates per decision (incl. hold): mean {np.mean(n_cands):.1f}, "
          f"min {min(n_cands)}, max {max(n_cands)}")
    print(f"feature space {nf.N_FEAT}; active features per afterstate: mean {a.mean():.1f}, "
          f"max {a.max()}, density {a.mean() / nf.N_FEAT:.1%}")
    print("\nfeature churn vs parent (features added + removed per candidate)")
    print(f"{'lines':>6} {'candidates':>11} {'mean churn':>11}")
    for k in sorted(churn):
        print(f"{k:>6} {len(churn[k]):>11} {np.mean(churn[k]):>11.1f}")
    print(f"\nincremental vs full accumulator, all candidates: max abs error {max_err:.2e}")
    print("sim vs env on the choices we actually played -> mismatches: "
          f"lines {c['lines_mismatch']}, done {c['done_mismatch']}, board {c['board_mismatch']}, "
          f"b2b/combo {c['b2b_combo_mismatch']}, unplayable {c['could_not_play_choice']}")
    print(f"clears played: 1={c['lines_1']} 2={c['lines_2']} 3={c['lines_3']} 4={c['lines_4']}; "
          f"T-spin choices the env would not credit: {c['tspin_choices_not_credited_by_env']}")


if __name__ == "__main__":
    main()
