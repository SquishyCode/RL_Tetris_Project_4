"""
targets.py - TD targets for shaped afterstate learning (no torch, so it can be unit-tested).

Notation: a_t = afterstate chosen at step t, PHI_t = shaping potential (0 if a_t is terminal),
r_{t+1} = REWARD_SCALE * (attack - garbage taken) for the move into a_{t+1}, V' = the network.

    non-final:  y_t = r_{t+1} - PHI_t + gamma * (PHI_{t+1} + V'_target(a_{t+1}))
    final:      y_T = outcome - PHI_T          outcome in {+1 win, 0 draw/timeout, -1 loss}

With PHI = 0 this is plain TD(0). A move that tops out has its raw reward stored (not -1): the
loss is carried once, by the outcome target of the terminal afterstate.
"""


def shaped_target(r_next, phi, phi_next, v_next, done, outcome, gamma):
    """Works on floats, numpy arrays and torch tensors (`done` is 1.0 / 0.0)."""
    return done * (outcome - phi) + (1.0 - done) * (r_next - phi + gamma * (phi_next + v_next))


def transitions_from_match(res):
    """Finished match -> list of (idx, bucket, r_next, next_idx, next_bucket, done, outcome,
    phi, phi_next)."""
    out = []
    for seat in (0, 1):
        traj = res["traj"][seat]
        outcome = float(res["winner"]) * (1 if seat == 0 else -1)
        for t, info in enumerate(traj):
            if t + 1 < len(traj):
                n = traj[t + 1]
                out.append((info["idx"], info["bucket"], n["reward"], n["idx"], n["bucket"],
                            0.0, 0.0, info["phi"], n["phi"]))
            else:
                out.append((info["idx"], info["bucket"], 0.0, info["idx"], info["bucket"],
                            1.0, outcome, info["phi"], 0.0))
    return out
