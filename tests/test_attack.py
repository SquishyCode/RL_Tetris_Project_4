"""
test_attack.py - checks the attack model against values worked out by hand from the C#
TETR.IO environment (LineInfo.AnnounceLines, Garbage.cs), plus spin detection and invariants.

Run from the project root:  python -m tests.test_attack
"""
import numpy as np

from tetris import game, sim
from tetris.game import tetrio_attack as atk

FRESH = -1   # tetris/sim combo convention: -1 = no combo yet


def check(name, got, want):
    assert got == want, f"{name}: got {got}, expected {want}"


def test_base_values():
    # (lines, spin) -> attack, with no b2b chain and no combo
    for (lines, spin), want in {(1, None): 0, (2, None): 1, (3, None): 2, (4, None): 4,
                                (1, "full"): 2, (2, "full"): 4, (3, "full"): 6,
                                (1, "mini"): 0, (2, "mini"): 1}.items():
        check(f"base {lines} {spin}", atk(lines, spin, False, 0, FRESH)[0], want)
    check("no lines", atk(0, "full", False, 3, 5), (0, 3, -1))      # b2b kept, combo reset


def test_b2b_chain():
    # hand-worked: bonus(n) = floor(1 + ln(0.8n + 1)) + (n == 1 ? 0 : 1 + frac(ln(0.8n + 1))) / 3
    # n=1: 1.000  n=2: 1.652  n=3: 2.408  n=7: 2.629  n=8: 3.334   (n = chain length - 1)
    for btb_before, want in {0: 4, 1: 5, 2: 5, 3: 6, 7: 6, 8: 7}.items():
        a, new_btb, _ = atk(4, None, False, btb_before, FRESH)
        check(f"tetris btb {btb_before}", a, want)
        check(f"new btb {btb_before}", new_btb, btb_before + 1)
    check("tspin double btb1", atk(2, "full", False, 1, FRESH)[0], 5)
    check("mini double btb1", atk(2, "mini", False, 1, FRESH)[0], 2)      # 1 + 1
    check("mini keeps chain", atk(1, "mini", False, 2, FRESH)[1], 3)      # mini counts as difficult
    check("easy clear resets chain", atk(2, None, False, 5, FRESH)[1:], (0, 0))


def test_combo():
    # sim-convention combo: previous combo c -> C# Combo = c + 2
    for prev, want in {0: 0, 1: 1, 2: 1, 4: 1, 5: 2}.items():          # singles: ln(1.25(C-1)+1) floor
        check(f"single prev combo {prev}", atk(1, None, False, 0, prev)[0], want)
    check("double c=3", atk(2, None, False, 0, 1)[0], 1)       # 1 * 1.5 = 1.5
    check("double c=5", atk(2, None, False, 0, 3)[0], 2)       # 1 * 2.0
    check("quad c=3", atk(4, None, False, 0, 1)[0], 6)         # 4 * 1.5
    check("quad b2b c=3", atk(4, None, False, 1, 1)[0], 7)     # (4 + 1) * 1.5 = 7.5
    check("new combo", atk(1, None, False, 0, 4)[2], 5)


def test_all_clear():
    check("single PC", atk(1, None, True, 0, FRESH)[0], 10)
    check("quad PC", atk(4, None, True, 0, FRESH)[0], 14)


def test_spin_rule():
    def board_with(*cells):
        m = sim.empty_board()
        for r, c in cells:
            m[r, c] = True
        return m
    pose = (30, 4, 0)                         # T pointing up; corners (30,4) (30,6) | (32,4) (32,6)
    tl, tr, bl, br = (30, 4), (30, 6), (32, 4), (32, 6)
    check("2 corners", sim.spin_type(board_with(tl, tr), pose, False), None)
    check("both front + 1 back", sim.spin_type(board_with(tl, tr, bl), pose, False), "full")
    check("1 front + 2 back", sim.spin_type(board_with(tl, bl, br), pose, False), "mini")
    check("1 front + 2 back, 5th kick", sim.spin_type(board_with(tl, bl, br), pose, True), "full")
    check("all 4", sim.spin_type(board_with(tl, tr, bl, br), pose, False), "full")
    pose2 = (30, 4, 2)                        # pointing down: front corners are the bottom two
    check("rot2 front", sim.spin_type(board_with(bl, br, tl), pose2, False), "full")
    check("rot2 back-only pair", sim.spin_type(board_with(tl, tr, bl), pose2, False), "mini")


def test_tspin_double_found():
    """A classic T-spin double: some candidate must clear 2 lines with a full spin."""
    vis = np.zeros((20, 10), dtype=bool)
    vis[19, :] = True; vis[19, 4] = False                       # bottom row, gap at col 4
    vis[18, :] = True; vis[18, 3:6] = False                     # row above, 3-wide gap
    vis[17, 3] = True                                           # overhang above the left arm
    st = sim.State(sim.from_visible(vis), "T", ["I", "O", "S", "Z", "L"])
    cands = [c for c in sim.candidates(st) if c.piece == "T"]
    spins = [(c.result.lines, c.result.spin) for c in cands if c.result.spin]
    assert (2, "full") in spins, f"no T-spin double found; spin candidates: {spins}"
    c = next(c for c in cands if c.result.lines == 2 and c.result.spin == "full")
    check("env-rule agrees", bool(c.result.tspin), True)
    check("attack", atk(c.result.lines, c.result.spin, c.result.perfect_clear, 0, FRESH)[0], 4)


def test_garbage_packets():
    p = game.Player(np.random.default_rng(0))
    p.receive(3); p.receive(2)
    check("pending", p.pending, 5)
    rows = p._take_rows(4)                       # packet 1 (3 rows) then 1 row of packet 2
    check("rows of one packet share a hole", len(set(rows[:3])), 1)
    check("remaining", p.packets, [1])
    check("partial packet keeps its hole", rows[3], p.hole)
    p2 = game.Player(np.random.default_rng(1))
    p2.receive(4); p2.receive(3)
    p2._cancel(5)                                # cancels oldest packet first
    check("cancel order", p2.packets, [2])
    p3 = game.Player(np.random.default_rng(2))   # garbage cap: 12 pending, no clear -> 8 rise
    p3.receive(12)
    c = next(c for c in p3.candidates() if c.result.lines == 0)
    out = p3.preview(c)
    check("cap rise", (out.rise, out.new_pending), (game.GARBAGE_CAP, 12 - game.GARBAGE_CAP))


def test_topout_rule():
    """Death = the next piece cannot spawn (not 'a block on row 21')."""
    p = game.Player(np.random.default_rng(0))
    m = sim.empty_board()
    m[21, 5] = True                              # old rule would call this topped out
    check("row 21 alone is fine", p._spawn_blocked(m, "T"), False)
    check("rising 1 row blocks the spawn", p._spawn_blocked(m, "T", shift=1), True)
    m2 = sim.empty_board()
    m2[20, 5] = True                             # inside T's spawn cells
    check("blocked spawn", p._spawn_blocked(m2, "T"), True)


def test_kicks_and_180():
    for k in ("others", "I"):
        check(f"{k} has 12 transitions", sorted(sim.KICKS[k]), sorted([1, 10, 12, 21, 23, 32, 30, 3, 2, 13, 20, 31]))
    rng = np.random.default_rng(0)
    extra = 0
    for _ in range(60):
        vis = np.zeros((20, 10), dtype=bool)
        for r in range(20 - int(rng.integers(0, 10)), 20):
            row = rng.random(10) < 0.8
            row[rng.integers(10)] = False
            vis[r] = row
        occ = sim.from_visible(vis)
        for name in "IJLOSTZ":
            sim.ALLOW_180 = False
            without = set(sim.legal_placements(occ, name))
            sim.ALLOW_180 = True
            with180 = set(sim.legal_placements(occ, name))
            assert without <= with180, "180 turns must only add placements"
            extra += len(with180 - without)
    assert extra > 0, "expected some placements reachable only by 180 turns"
    print(f"   180-degree turns added {extra} placements over 420 (board, piece) pairs")


def test_random_game_invariants(n_games=40):
    """Cell conservation, garbage accounting, bag order, queue size, intact walls."""
    class Rand:
        def __init__(self, s): self.r = np.random.default_rng(s)
        def choose(self, me, opp, cands):
            safe = [c for c in cands if not c.result.topped_out] or cands
            return safe[int(self.r.integers(len(safe)))], None
    for g in range(n_games):
        rng = np.random.default_rng(g)
        orig = game.Player._draw
        def logged(self, _orig=orig):
            piece = _orig(self)
            self.__dict__.setdefault("_log", []).append(piece)
            return piece
        game.Player._draw = logged
        try:
            p0, p1 = game.Player(np.random.default_rng(1000 + g)), game.Player(np.random.default_rng(2000 + g))
        finally:
            game.Player._draw = orig
        game.Player._draw = logged             # keep logging while the game is played
        ps = [p0, p1]
        agents = [Rand(g), Rand(g + 99)]
        drawn = [ps[0].__dict__['_log'], ps[1].__dict__['_log']]   # every piece ever drawn, in order
        sent = [0, 0]; cancelled = [0, 0]; got_pending = [0, 0]
        for _ in range(60):
            for i in (0, 1):
                me, opp = ps[i], ps[1 - i]
                cands = me.candidates()
                if not cands:
                    break
                cell_before = int(me.occ[0:40, 1:11].sum())
                c, _ = agents[i].choose(me, opp, cands)
                pend_before = me.pending
                out = me.apply(c)
                check("terminal flag matches real death", me.dead, c.result.topped_out)
                # garbage accounting for this move
                check("attack split", out.attack, out.cancelled + out.send)
                check("pending after", me.pending, pend_before - out.cancelled - out.rise)
                # cells: +4 piece, -10 per cleared line, +9 per garbage row
                lines = c.result.lines
                cell_after = int(me.occ[0:40, 1:11].sum())
                if not me.dead:
                    check("cells", cell_after, cell_before + 4 - 10 * lines + 9 * out.rise)
                # walls, floor
                assert me.occ[:, 0].all() and me.occ[:, 11].all() and me.occ[40].all()
                assert len(me.queue) == 5
                opp.receive(out.send)
                sent[i] += out.send
                if me.dead:
                    break
            if p0.dead or p1.dead:
                break
        game.Player._draw = orig
        # 7-bag: the first 7 draws are a permutation, and so is each aligned block of 7
        for i in (0, 1):
            seq = drawn[i]
            for k in range(0, len(seq) - 6, 7):
                assert sorted(seq[k:k + 7]) == sorted(sim.PIECES), f"bag broken at {k}: {seq[k:k+7]}"
    print(f"invariants OK over {n_games} random games")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
