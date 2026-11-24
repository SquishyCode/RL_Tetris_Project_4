"""
sim.py - rules engine that mirrors EricBastos/Tetris-RL, so we can compute
afterstates for hypothetical placements (which the environment itself cannot do).

Coordinates follow the environment exactly:
  * board matrix is 41 x 12: rows 0..39 are the playfield (rows 20..39 visible),
    row 40 is the floor, columns 0 and 11 are walls
  * a pose (line, col, rot) puts the rotation's matrix with its top-left at (line, col)
  * pieces spawn at pose (19, 4, 0); down = line + 1

Everything here is pure Python/numpy and independent of pygame.
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np

ROWS, COLS = 41, 12
VIS_TOP, VIS_BOT = 20, 40          # visible rows [20, 40)
TOPOUT_ROW = 21                    # env ends the game if any block is on this row
SPAWN = (19, 4, 0)
PIECES = "IJLOSTZ"

LIB = {
    "I": {0: [[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
          1: [[0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 1, 0]],
          2: [[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]],
          3: [[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]]},
    "J": {0: [[1, 0, 0], [1, 1, 1], [0, 0, 0]],
          1: [[0, 1, 1], [0, 1, 0], [0, 1, 0]],
          2: [[0, 0, 0], [1, 1, 1], [0, 0, 1]],
          3: [[0, 1, 0], [0, 1, 0], [1, 1, 0]]},
    "L": {0: [[0, 0, 1], [1, 1, 1], [0, 0, 0]],
          1: [[0, 1, 0], [0, 1, 0], [0, 1, 1]],
          2: [[0, 0, 0], [1, 1, 1], [1, 0, 0]],
          3: [[1, 1, 0], [0, 1, 0], [0, 1, 0]]},
    "O": {r: [[0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]] for r in range(4)},
    "S": {0: [[0, 1, 1], [1, 1, 0], [0, 0, 0]],
          1: [[0, 1, 0], [0, 1, 1], [0, 0, 1]],
          2: [[0, 0, 0], [0, 1, 1], [1, 1, 0]],
          3: [[1, 0, 0], [1, 1, 0], [0, 1, 0]]},
    "T": {0: [[0, 1, 0], [1, 1, 1], [0, 0, 0]],
          1: [[0, 1, 0], [0, 1, 1], [0, 1, 0]],
          2: [[0, 0, 0], [1, 1, 1], [0, 1, 0]],
          3: [[0, 1, 0], [1, 1, 0], [0, 1, 0]]},
    "Z": {0: [[1, 1, 0], [0, 1, 1], [0, 0, 0]],
          1: [[0, 0, 1], [0, 1, 1], [0, 1, 0]],
          2: [[0, 0, 0], [1, 1, 0], [0, 1, 1]],
          3: [[0, 1, 0], [1, 1, 0], [1, 0, 0]]},
}

# kick offsets are (dx, dy) with dy > 0 meaning DOWN (same as the environment)
KICKS = {
    "others": {1: [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
               10: [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
               12: [(0, 0), (1, 0), (1, 1), (0, -2), (1, -2)],
               21: [(0, 0), (-1, 0), (-1, -1), (0, 2), (-1, 2)],
               23: [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)],
               32: [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
               30: [(0, 0), (-1, 0), (-1, 1), (0, -2), (-1, -2)],
               3: [(0, 0), (1, 0), (1, -1), (0, 2), (1, 2)]},
    "I": {1: [(0, 0), (-2, 0), (1, -1), (-2, 1), (1, -2)],
          10: [(0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2)],
          12: [(0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1)],
          21: [(0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1)],
          23: [(0, 0), (2, 0), (-1, 0), (2, -1), (-1, 2)],
          32: [(0, 0), (-2, 0), (1, 0), (-2, 1), (1, -2)],
          30: [(0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1)],
          3: [(0, 0), (-1, 0), (2, 0), (-1, -2), (2, 1)]},
}

CELLS = {p: {r: [(i, j) for i, row in enumerate(m) for j, v in enumerate(row) if v]
             for r, m in rots.items()} for p, rots in LIB.items()}


# ------------------------------------------------------------------ board helpers
def empty_board() -> np.ndarray:
    occ = np.zeros((ROWS, COLS), dtype=bool)
    occ[:, 0] = occ[:, COLS - 1] = True
    occ[ROWS - 1, :] = True
    return occ


def from_visible(vis: np.ndarray) -> np.ndarray:
    """Build a full occupancy matrix from a 20x10 visible board."""
    occ = empty_board()
    occ[VIS_TOP:VIS_BOT, 1:11] = vis.astype(bool)
    return occ


def visible(occ: np.ndarray) -> np.ndarray:
    return occ[VIS_TOP:VIS_BOT, 1:11].copy()


def abs_cells(name: str, pose: Tuple[int, int, int]) -> FrozenSet[Tuple[int, int]]:
    line, col, rot = pose
    return frozenset((line + i, col + j) for i, j in CELLS[name][rot])


def _collides(g, cells, line, col) -> bool:
    for i, j in cells:
        r, c = line + i, col + j
        if r < 0 or c < 0 or r >= ROWS or c >= COLS or g[r][c]:
            return True
    return False


# ------------------------------------------------------------------ move generation
@dataclass
class Placement:
    cells: FrozenSet[Tuple[int, int]]   # absolute (row, col) cells the piece occupies
    pose: Tuple[int, int, int]          # one pose that produces these cells
    rot_last: bool                      # some path reaches it with a rotation as the last move


def legal_placements(occ: np.ndarray, name: str) -> Dict[FrozenSet, Placement]:
    """All distinct lock positions reachable with left/right/down/cw/ccw (SRS kicks),
    deduplicated by occupied cells, like the environment does."""
    g = occ.tolist()
    cells_by_rot = CELLS[name]
    kicks = KICKS["I" if name == "I" else "others"]

    seen: Dict[Tuple[int, int, int], bool] = {SPAWN: False}
    dq = deque([SPAWN])
    while dq:
        line, col, rot = dq.popleft()
        nxt = []
        for nl, nc in ((line, col - 1), (line, col + 1), (line + 1, col)):
            if not _collides(g, cells_by_rot[rot], nl, nc):
                nxt.append(((nl, nc, rot), False))
        for new_rot in ((rot + 1) % 4, (rot - 1) % 4):
            key = rot * 10 + new_rot
            for dx, dy in kicks[key]:
                if not _collides(g, cells_by_rot[new_rot], line + dy, col + dx):
                    nxt.append(((line + dy, col + dx, new_rot), True))
                    break
        for state, is_rot in nxt:
            if state not in seen:
                seen[state] = is_rot
                dq.append(state)
            elif is_rot:
                seen[state] = True

    out: Dict[FrozenSet, Placement] = {}
    for (line, col, rot), by_rot in seen.items():
        if _collides(g, cells_by_rot[rot], line + 1, col):       # resting on something
            key = abs_cells(name, (line, col, rot))
            if key in out:
                out[key].rot_last = out[key].rot_last or by_rot
            else:
                out[key] = Placement(key, (line, col, rot), by_rot)
    return out


# ------------------------------------------------------------------ applying a placement
def tspin_env_rule(m: np.ndarray, pose: Tuple[int, int, int]) -> bool:
    """The environment's T-spin test: both 'front' corners plus at least one back corner."""
    line, col, rot = pose
    tl, tr = m[line][col], m[line][col + 2]
    bl, br = m[line + 2][col], m[line + 2][col + 2]
    if rot == 0:
        return bool(tl and tr and (bl or br))
    if rot == 1:
        return bool(tr and br and (tl or bl))
    if rot == 2:
        return bool(bl and br and (tl or tr))
    return bool(tl and bl and (tr or br))


@dataclass
class Result:
    occ: np.ndarray
    lines: int
    perfect_clear: bool
    tspin: bool          # env-rule T-spin (only meaningful if lines > 0 and rot_last)
    topped_out: bool


def apply_placement(occ: np.ndarray, name: str, pl: Placement) -> Result:
    g = occ.copy()
    for r, c in pl.cells:
        g[r, c] = True
    full = [r for r in range(19, 40) if g[r, 1:11].all()]
    n = len(full)
    tspin = bool(n and name == "T" and pl.rot_last and tspin_env_rule(g, pl.pose))
    if n:
        keep = [r for r in range(ROWS) if r not in set(full)]
        top = np.zeros((n, COLS), dtype=bool)
        top[:, 0] = top[:, COLS - 1] = True
        g = np.vstack([top, g[keep]])
    pc = not g[0:40, 1:11].any()
    return Result(g, n, bool(pc), tspin, bool(g[TOPOUT_ROW, 1:11].any()))


# ------------------------------------------------------------------ attack bookkeeping
# NOTE: this is a guideline-style approximation, NOT Fusion's Season 2 table. Replace
# ATTACK_BASE / COMBO_BONUS / PC_ATTACK to match whatever objective you want.
ATTACK_BASE = {  # (lines, tspin) -> attack
    (1, False): 0, (2, False): 1, (3, False): 2, (4, False): 4,
    (1, True): 2, (2, True): 4, (3, True): 6,
}
COMBO_BONUS = [0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5]
PC_ATTACK = 10
B2B_BONUS = 1


def score_clear(lines: int, tspin: bool, pc: bool, b2b: bool, combo: int):
    """Returns (attack, new_b2b, new_combo). combo starts at -1, like the environment."""
    if lines == 0:
        return 0, b2b, -1
    combo = combo + 1
    difficult = lines == 4 or tspin
    attack = ATTACK_BASE.get((lines, tspin), 0)
    if difficult and b2b:
        attack += B2B_BONUS
    attack += COMBO_BONUS[min(combo, len(COMBO_BONUS) - 1)]
    if pc:
        attack += PC_ATTACK
    return attack, difficult, combo


# ------------------------------------------------------------------ full game state
@dataclass
class State:
    occ: np.ndarray
    current: str
    queue: List[str]                 # upcoming pieces (next 5)
    hold: Optional[str] = None
    has_held: bool = False
    b2b: bool = False
    combo: int = -1


@dataclass
class Candidate:
    used_hold: bool
    piece: str
    placement: Placement
    result: Result
    attack: int
    b2b: bool
    combo: int


def candidates(state: State) -> List[Candidate]:
    """Every afterstate reachable this turn (placing the current piece, or holding first).
    Queue/bag refill is the caller's job; for a hold on an empty slot the next queue
    piece is the one placed."""
    out: List[Candidate] = []
    options = [(False, state.current)]
    if not state.has_held:
        options.append((True, state.hold if state.hold else (state.queue[0] if state.queue else None)))
    for used_hold, piece in options:
        if piece is None:
            continue
        for pl in legal_placements(state.occ, piece).values():
            res = apply_placement(state.occ, piece, pl)
            atk, b2b, combo = score_clear(res.lines, res.tspin, res.perfect_clear,
                                          state.b2b, state.combo)
            out.append(Candidate(used_hold, piece, pl, res, atk, b2b, combo))
    return out
