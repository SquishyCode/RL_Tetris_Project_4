"""
Smoke test for EricBastos/Tetris-RL (MIT): runs headless, plays random placements,
and reports legal-action counts, speed, observation shapes, and bag behaviour.

Usage:
    git clone https://github.com/EricBastos/Tetris-RL.git
    pip install pygame numpy
    python env_smoke_test.py ./Tetris-RL
"""
import os, sys, time, random
os.environ["SDL_VIDEODRIVER"]="dummy"; os.environ["SDL_AUDIODRIVER"]="dummy"
REPO = sys.argv[1] if len(sys.argv) > 1 else "./Tetris-RL"
sys.path.insert(0, os.path.abspath(REPO))
os.chdir(REPO)  # the game loads assets relative to its own folder
import io, contextlib
from tetris.gamemodes.tetris import TetrisMode
random.seed(0)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    env = TetrisMode()
    actions = env.reset()
print("reset() returned", len(actions), "actions; sample:", actions[:4], "...", actions[-2:])
n_actions=[]; t0=time.time(); steps=0; games=0; lens=[]; cur=0
stats={"lines":0,"tspin":0,"b2b":0,"pc":0}
with contextlib.redirect_stdout(buf):
    while steps < 400:
        a = random.choice([x for x in actions if x[2]!=4] or actions)
        state, info, pieces, actions, done = env.step(a)
        steps+=1; cur+=1; n_actions.append(len(actions))
        stats["lines"]+=info[0]; stats["tspin"]+=bool(info[2]); stats["b2b"]+=bool(info[1]); stats["pc"]+=bool(info[3])
        if done:
            games+=1; lens.append(cur); cur=0; actions=env.reset()
dt=time.time()-t0
print(f"{steps} steps in {dt:.1f}s -> {steps/dt:.1f} steps/s")
print("games ended:", games, "lengths:", lens[:10])
print("legal actions per state: min", min(n_actions), "max", max(n_actions), "mean %.1f"%(sum(n_actions)/len(n_actions)))
print("state shape", state.shape, "dtype", state.dtype, "| pieces vector (cur+5 next+hold):", ''.join(map(chr,pieces)))
print("line_info = [cleared, b2b, tspin, perfect_clear, combo] e.g.", info, stats)
# bag check at fresh reset
with contextlib.redirect_stdout(buf):
    env.reset()
first14 = env.current_bag + env.next_bag
print("fresh bags: current", ''.join(env.current_bag), " next", ''.join(env.next_bag), "-> identical order:", env.current_bag==env.next_bag)
