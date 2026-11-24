#!/usr/bin/env python3
"""
Checks tetris_sim.py against the real Tetris-RL environment.

  A. Play games in the env (random / greedy / hold actions). Before every step, compare the
     env's legal placements with ours; after every step, compare the resulting board,
     lines cleared, perfect-clear flag, top-out, B2B and combo.
  B. Call the env's own clear_lines() on random boards and compare with apply_placement().
  C. Force T-spin setups into the env and step it, to see whether the env ever reports one.

Usage:
    python verify_sim_vs_env.py ./Tetris-RL --steps 1500 --seed 0 [--record steps.pkl]
Requires: pip install pygame numpy.  Put this file next to tetris_sim.py.
"""
import argparse
import contextlib
import io
import os
import pickle
import random
import sys
from collections import Counter

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ap = argparse.ArgumentParser()
ap.add_argument("repo", nargs="?", default="./Tetris-RL")
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--p-hold", type=float, default=0.15)
ap.add_argument("--p-greedy", type=float, default=0.75)
ap.add_argument("--clear-trials", type=int, default=600)
ap.add_argument("--record", type=str, default="")
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO = os.path.abspath(args.repo)
sys.path.insert(0, REPO)
os.chdir(REPO)  # the game loads assets relative to its own folder

from tetris import sim  # noqa: E402
from tetris.gamemodes.tetris import TetrisMode  # noqa: E402
from tetris.tiles import Tetromino  # noqa: E402
from tetris.rl import ListMoves  # noqa: E402

random.seed(args.seed)
rng = random.Random(args.seed + 1)
np.random.seed(args.seed)
quiet = io.StringIO()


def occ_of(env):
    return env.board.matrix != "E"


def heuristic(res):
    v = sim.visible(res.occ)
    h = np.where(v.any(axis=0), 20 - np.argmax(v, axis=0), 0)
    holes = int((h - v.sum(axis=0)).sum())
    bump = int(np.abs(np.diff(h)).sum())
    return -0.51 * h.sum() - 0.36 * holes - 0.18 * bump + 0.76 * res.lines


# ---------------------------------------------------------------------------- A
def part_a():
    c = Counter()
    examples = {}

    def note(kind, msg):
        c[kind] += 1
        examples.setdefault(kind, []).append(msg) if len(examples.get(kind, [])) < 3 else None

    records = []
    with contextlib.redirect_stdout(quiet):
        env = TetrisMode()
        env.reset()
    just_swapped = False
    for _ in range(args.steps):
        with contextlib.redirect_stdout(quiet):
            occ, cur = occ_of(env), env.current_tetromino.name
        if not env.moves:
            with contextlib.redirect_stdout(quiet):
                env.reset()
            just_swapped = False
            continue

        # ---- placements: env vs ours
        mine = sim.legal_placements(occ, cur)
        env_sets = {sim.abs_cells(cur, mv[-1]) for mv in env.moves}
        only_env, only_mine = env_sets - set(mine), set(mine) - env_sets
        c["placement_checks"] += 1
        if only_env or only_mine:
            kind = "placement_mismatch_after_hold_swap" if just_swapped else "placement_mismatch"
            note(kind, f"piece {cur}: env-only {len(only_env)}, ours-only {len(only_mine)}")
        elif just_swapped:
            c["placement_ok_after_hold_swap"] += 1
        c["env_actions_total"] += len(env_sets)

        # ---- choose an action
        hold_before, q0 = env.hold_tetromino, (env.current_bag + env.next_bag)[env.current_bag_index]
        b2b_before, combo_before = env.back_to_back, env.combo
        if (not env.has_held) and rng.random() < args.p_hold:
            action = (0, 0, 4)
        else:
            poses = [mv[-1] for mv in env.moves]
            scored = []
            for p in poses:
                pl = mine.get(sim.abs_cells(cur, p))
                scored.append((heuristic(sim.apply_placement(occ, cur, pl)) if pl else -1e9, p))
            action = (max(scored)[1] if rng.random() < args.p_greedy else rng.choice(poses))

        with contextlib.redirect_stdout(quiet):
            state, info, pieces, moves, done = env.step(action)

        # ---- hold action: check swap semantics
        if action[2] == 4:
            c["hold_steps"] += 1
            exp_cur = q0 if hold_before in ("", "E") else hold_before
            ok = env.current_tetromino.name == exp_cur and env.hold_tetromino == cur
            c["hold_semantics_ok" if ok else "hold_semantics_bad"] += 1
            just_swapped = hold_before not in ("", "E")
            continue
        just_swapped = False

        # ---- placement: afterstate checks
        pl = mine.get(sim.abs_cells(cur, action))
        if pl is None:
            note("pose_not_in_ours", f"{cur} {action}")
            continue
        res = sim.apply_placement(occ, cur, pl)
        c["steps_checked"] += 1
        c["lines_" + str(res.lines)] += 1
        if res.lines != info[0]:
            note("lines_mismatch", f"ours {res.lines} env {info[0]}")
        if res.perfect_clear != bool(info[3]):
            note("pc_mismatch", f"ours {res.perfect_clear} env {info[3]}")
        if res.topped_out != bool(done):
            note("done_mismatch", f"ours {res.topped_out} env {done}")
        if res.tspin:
            c["our_tspin_cases"] += 1
            c["env_reported_tspin_when_we_did"] += int(bool(info[2]))
        if info[2]:
            c["env_tspin_true"] += 1
        if not done:
            if not np.array_equal(sim.visible(res.occ), state[:, :, 0] > 0.5):
                note("board_mismatch", f"{cur} {action}")
            else:
                c["board_ok"] += 1
            # env never flags T-spins (see part C), so compare against tspin=False bookkeeping
            _, b2b_pred, combo_pred = sim.score_clear(res.lines, False, res.perfect_clear,
                                                      b2b_before, combo_before)
            if bool(info[1]) != b2b_pred:
                note("b2b_mismatch", f"ours {b2b_pred} env {info[1]}")
            if info[4] != (combo_pred if res.lines else 0):
                note("combo_mismatch", f"ours {combo_pred} env {info[4]}")
        records.append(dict(board=sim.visible(occ).astype(np.uint8), piece=cur, pose=action,
                            lines=info[0], b2b=bool(info[1]), tspin=bool(info[2]),
                            pc=bool(info[3]), combo=info[4], done=bool(done)))
    return c, examples, records


# ---------------------------------------------------------------------------- B / C helpers
def build_tspin_board(rows=(33, 40)):
    """Random board where a chosen T pose touches rows that become full once it is placed,
    with its four bounding-box corners randomly filled. Returns (occ_before, pose) or None."""
    rot, line, col = rng.randrange(4), rng.randrange(34, 39), rng.randrange(0, 8)
    occ = sim.empty_board()
    for r in range(*rows):
        for c in range(1, 11):
            if rng.random() < 0.45:
                occ[r, c] = True
    cells = sim.abs_cells("T", (line, col, rot))
    if any(not (1 <= c <= 10) for _, c in cells):
        return None
    for r, c in cells:
        occ[r, c] = False
    for r in {r for r, _ in cells}:
        for c in range(1, 11):
            if (r, c) not in cells:
                occ[r, c] = True
    for dr in (0, 2):
        for dc in (0, 2):
            r, c = line + dr, col + dc
            if r < 40 and 1 <= c <= 10 and (r, c) not in cells and rng.random() < 0.5:
                occ[r, c] = True
    return occ, (line, col, rot)


def to_matrix(occ):
    mat = np.full((41, 12), "E", dtype="<U1")
    mat[occ] = "I"
    mat[:, 0] = mat[:, 11] = "B"
    mat[40, :] = "B"
    return mat


# ---------------------------------------------------------------------------- B
def part_b(env):
    """Env's own clear_lines() vs ours, on boards built to produce many T-spin positives
    and negatives (the last move is declared a rotation)."""
    c = Counter()
    bad = []
    for _ in range(args.clear_trials):
        built = build_tspin_board()
        if built is None:
            continue
        occ, (line, col, rot) = built
        mat = to_matrix(occ)
        for i, j in sim.CELLS["T"][rot]:
            mat[line + i, col + j] = "T"
        with contextlib.redirect_stdout(quiet):
            env.board.matrix = mat.copy()
            out = env.board.clear_lines("T", (line, col), rot, "Rotate Clockwise", 0)
        pl = sim.Placement(sim.abs_cells("T", (line, col, rot)), (line, col, rot), True)
        res = sim.apply_placement(occ, "T", pl)
        c["trials"] += 1
        c["with_clears"] += int(out[0] > 0)
        c["tspin_true_env"] += int(bool(out[2]))
        c["tspin_true_ours"] += int(res.tspin)
        ok = (out[0] == res.lines and bool(out[1]) == res.perfect_clear
              and bool(out[2]) == res.tspin and np.array_equal(env.board.matrix != "E", res.occ))
        c["match" if ok else "mismatch"] += 1
        if not ok and len(bad) < 3:
            bad.append((line, col, rot, out, res.lines, res.perfect_clear, res.tspin))
    return c, bad


# ---------------------------------------------------------------------------- C
def part_c(env):
    """Force positions where our engine finds a reachable T-spin, then step the env."""
    c = Counter()
    for _ in range(6000):
        if c["cases"] >= 15:
            break
        built = build_tspin_board()
        if built is None:
            continue
        occ, _pose = built
        mat = to_matrix(occ)
        for pl in sim.legal_placements(occ, "T").values():
            res = sim.apply_placement(occ, "T", pl)
            if not (res.tspin and res.lines > 0 and not res.topped_out):
                continue
            with contextlib.redirect_stdout(quiet):
                env.board.matrix = mat.copy()
                env.board.recreate_board()
                env.current_tetromino = Tetromino(env.board, "T", env.board_position,
                                                  env.settings, env.screen)
                env.moves = ListMoves(env.board, "T").list_moves()
                env.has_held, env.back_to_back, env.combo = False, False, -1
                pose = next((mv[-1] for mv in env.moves
                             if sim.abs_cells("T", mv[-1]) == pl.cells), None)
                if pose is None:
                    continue
                _, info, _, _, _ = env.step(pose)
            c["cases"] += 1
            c["env_lines_match"] += int(info[0] == res.lines)
            c["env_reported_tspin"] += int(bool(info[2]))
            break
    with contextlib.redirect_stdout(quiet):
        env.reset()
    return c


# ---------------------------------------------------------------------------- run
def main():
    print(f"A. Playing {args.steps} env steps (hold p={args.p_hold}, greedy p={args.p_greedy}) ...")
    ca, ex, records = part_a()
    print("B. Comparing clear_lines() on random boards ...")
    with contextlib.redirect_stdout(quiet):
        env = TetrisMode()
        env.reset()
    cb, bad = part_b(env)
    print("C. Forcing T-spin setups through env.step() ...")
    cc = part_c(env)

    print("\n================ RESULTS ================")
    print(f"[A] placement sets compared: {ca['placement_checks']}, "
          f"mismatches: {ca['placement_mismatch']}")
    print(f"    after a hold SWAP (held piece existed): ok {ca['placement_ok_after_hold_swap']}, "
          f"mismatched {ca['placement_mismatch_after_hold_swap']}")
    print(f"    hold semantics ok/bad: {ca['hold_semantics_ok']}/{ca['hold_semantics_bad']}")
    print(f"    placement steps checked: {ca['steps_checked']}; boards equal: {ca['board_ok']}; "
          f"board mismatches: {ca['board_mismatch']}")
    print(f"    lines/pc/done/b2b/combo mismatches: {ca['lines_mismatch']}/{ca['pc_mismatch']}/"
          f"{ca['done_mismatch']}/{ca['b2b_mismatch']}/{ca['combo_mismatch']}; "
          f"poses missing from ours: {ca['pose_not_in_ours']}")
    print(f"    clears seen: 1={ca['lines_1']} 2={ca['lines_2']} 3={ca['lines_3']} 4={ca['lines_4']}; "
          f"mean legal placements/state: {ca['env_actions_total'] / max(1, ca['placement_checks']):.1f}")
    print(f"[B] clear_lines trials: {cb['trials']} (with clears {cb['with_clears']}, "
          f"T-spins: env {cb['tspin_true_env']} / ours {cb['tspin_true_ours']}) -> match {cb['match']}, mismatch {cb['mismatch']}")
    print(f"[C] forced T-spin cases: {cc['cases']}; env lines matched ours: {cc['env_lines_match']}; "
          f"env reported a T-spin: {cc['env_reported_tspin']}")
    for k, v in ex.items():
        print(f"    example {k}: {v}")
    for b in bad:
        print("    clear_lines mismatch example:", b)
    if args.record:
        with open(args.record, "wb") as f:
            pickle.dump(records, f)
        print(f"recorded {len(records)} steps to {args.record}")


if __name__ == "__main__":
    main()
