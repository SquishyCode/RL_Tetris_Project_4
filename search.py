"""
search.py - beam search over the known preview, with the NNUE (or the heuristic) as evaluator.

SearchAgent has the same interface as the agents in agents.py: choose(me, opp, cands) -> (cand, info).

How it works
  * Layer 1 scores every legal placement (as the 1-ply NNUEAgent does) and keeps the best `beam`.
  * Each kept placement is applied to a deep copy of the player; that copy's placements are scored,
    and the best `beam` paths overall are kept; repeat until `depth` placements have been planned.
  * Path value = discounted rewards along the path + discounted value of the leaf afterstate,
    so with depth=1 it reproduces the 1-ply agent exactly. The first move of the best path is played.
  * Assumptions: single-agent (the opponent is not simulated, but its current height is a feature),
    one random sample of the unknown future pieces, and garbage that arrives later is ignored.

No peeking: the copy's bag is re-shuffled (same remaining pieces, which are public in a 7-bag, but
a fresh order) and its rng is replaced, so the search never sees the real hidden draw order. Queue
entries that are only sampled are hidden from the evaluator (_View), so it sees only what is known.
"""
import copy

import numpy as np


class _View:
    """Player view that shows only the first `known` queue entries (the rest are search samples)."""

    def __init__(self, player, known):
        self._p = player
        self._known = known

    def __getattr__(self, name):          # everything else comes from the real/cloned player
        return getattr(self._p, name)

    @property
    def queue(self):
        return self._p.queue[:max(self._known, 0)]

    def afterstate_info(self, c):
        hold, kq = self._p.afterstate_info(c)
        k = self._known - (1 if (c.used_hold and self._p.hold is None) else 0)
        return hold, kq[:max(k, 0)]


# ---------------------------------------------------------------- evaluators
class NNUEEvaluator:
    """Wraps agents.NNUEAgent: score = reward + gamma * (PHI + V'), terminal = -10 + reward."""

    dead = -11.0

    def __init__(self, nnue_agent):
        self.agent = nnue_agent
        self.gamma = nnue_agent.gamma
        self._snap = None

    def evaluate(self, view, opp, cands):
        items, rewards, term, scores = self.agent.score(view, opp, cands)
        self._snap = {"items": items, "raw": list(self.agent._raw), "phi": list(self.agent._phi)}
        return np.asarray(rewards, dtype=float), np.asarray(scores, dtype=float), list(term)

    def snapshot(self):
        return self._snap


class HeuristicEvaluator:
    """Teacher heuristic as a search evaluator (gamma = 1: rewards add up, leaf = board value)."""

    gamma = 1.0
    dead = -1000.0

    def __init__(self, w_attack: float = 2.0, w_rise: float = 1.5):
        self.w_attack, self.w_rise = w_attack, w_rise

    def evaluate(self, view, opp, cands):
        from teacher import W_LINES, board_value
        r, s, t = [], [], []
        for c in cands:
            out = view.preview(c)
            step = W_LINES * c.result.lines + self.w_attack * out.attack - self.w_rise * out.rise
            term = bool(c.result.topped_out)
            r.append(step)
            s.append(self.dead + step if term else step + board_value(c.result.occ[20:40, 1:11]))
            t.append(term)
        return np.array(r), np.array(s), t

    def snapshot(self):
        return None


# ---------------------------------------------------------------- agent
class SearchAgent:
    def __init__(self, evaluator, depth: int = 3, beam: int = 6, eps: float = 0.0, seed: int = 0):
        self.ev, self.depth, self.beam, self.eps = evaluator, max(1, depth), max(1, beam), eps
        self.rng = np.random.default_rng(seed)
        self.decisions = 0
        self.last_root = None    # per-root-candidate search values of the latest decision
        self.expansions = 0      # node expansions (each = one clone + one move generation + one scoring)

    @staticmethod
    def _known_after(c, hold, known):
        return known - (2 if (c.used_hold and hold is None) else 1)

    def choose(self, me, opp, cands):
        ev, g = self.ev, self.ev.gamma
        self.last_root = None
        known0 = len(me.queue)
        r, s, t = ev.evaluate(_View(me, known0), opp, cands)
        snap = ev.snapshot()
        self.decisions += 1

        if self.eps > 0 and self.rng.random() < self.eps:
            ok = [i for i, x in enumerate(t) if not x]
            best = int(self.rng.choice(ok)) if ok else int(np.argmax(s))
            return cands[best], self._info(snap, r, t, best)

        # sanitized copy of the player: fresh bag order, fresh rng (no peeking at hidden draws)
        root = copy.deepcopy(me)
        root.bag = [str(x) for x in self.rng.permutation(list(me.bag))]
        root.rng = np.random.default_rng(int(self.rng.integers(2 ** 31)))

        frontier = [{"root": i, "cand": c, "parent": root, "value": float(s[i]), "ret": float(r[i]),
                     "disc": g, "known": self._known_after(c, me.hold, known0), "term": bool(t[i])}
                    for i, c in enumerate(cands)]

        expanded = set()
        for _ in range(self.depth - 1):
            live = sorted((p for p in frontier if not p["term"] and p["known"] >= 0),
                          key=lambda p: -p["value"])[: self.beam]
            if not live:
                break
            expanded.update(p["root"] for p in live)
            keep = [p for p in frontier if p["term"] or p["known"] < 0]   # cannot grow further
            new = []
            for p in live:
                child = copy.deepcopy(p["parent"])
                child.apply(p["cand"])
                self.expansions += 1
                cs = [] if child.dead else child.candidates()
                if not cs:                                                # dead end
                    keep.append({**p, "value": p["ret"] + p["disc"] * ev.dead, "term": True})
                    continue
                cr, cscore, cterm = ev.evaluate(_View(child, p["known"]), opp, cs)
                for j, c in enumerate(cs):
                    new.append({"root": p["root"], "cand": c, "parent": child,
                                "value": p["ret"] + p["disc"] * float(cscore[j]),
                                "ret": p["ret"] + p["disc"] * float(cr[j]),
                                "disc": p["disc"] * g,
                                "known": self._known_after(c, child.hold, p["known"]),
                                "term": bool(cterm[j])})
            frontier = new + keep

        best = max(frontier, key=lambda p: p["value"])["root"]
        # per-root search value S_i = r_i + gamma * U_i, where U_i is the improved afterstate value;
        # roots that were never expanded keep their 1-ply value (so their target is neutral)
        vals = np.array(s, dtype=float)
        by_root = {}
        for p in frontier:
            if p["value"] > by_root.get(p["root"], -1e18):
                by_root[p["root"]] = p["value"]
        for i, v in by_root.items():
            vals[i] = v
        self.last_root = {"S": vals, "s0": np.asarray(s, dtype=float), "rewards": np.asarray(r, dtype=float),
                          "term": list(t), "snap": snap, "expanded": sorted(expanded), "chosen": best}
        return cands[best], self._info(snap, r, t, best)

    @staticmethod
    def _info(snap, r, t, i):
        """Training info for the chosen root move (same fields as NNUEAgent.choose), or None."""
        if snap is None:
            return None
        idx, bucket = snap["items"][i]
        return {"idx": idx, "bucket": bucket, "reward": snap["raw"][i],
                "terminal": bool(t[i]), "phi": snap["phi"][i]}
