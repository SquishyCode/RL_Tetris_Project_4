"""
runlog.py - one folder per training run, so hyperparameters and results stay together.

    runs/
      index.csv                       one summary row per run
      20261124_1530_run1/
        config.json                   args, network shape, reward + attack-table constants, git, versions
        metrics.csv                   one row per training iteration
        model.pt                      latest checkpoint
        eval.jsonl                    one JSON line per benchmark.py evaluation
"""
import csv
import json
import platform
import subprocess
import time
from pathlib import Path

INDEX_COLS = ["run_id", "name", "started", "status", "git_commit", "git_dirty", "iters_done",
              "lr", "gamma", "eps", "shaping", "shaping_lam", "seed", "save_every", "matches", "steps", "batch", "max_pieces",
              "target_sync",
              "final_loss", "final_attack_per_piece", "final_pieces", "minutes"]


def _git(*args):
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def git_info() -> dict:
    status = _git("status", "--porcelain")
    return {"git_commit": _git("rev-parse", "--short", "HEAD"),
            "git_dirty": None if status is None else bool(status)}


def versions() -> dict:
    v = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import numpy
        v["numpy"] = getattr(numpy, "__version__", "unknown")
    except ImportError:
        pass
    try:
        import torch
        v["torch"] = getattr(torch, "__version__", "unknown")
    except ImportError:
        pass
    return v


def game_constants() -> dict:
    """Attack table and other environment settings that change what the agent optimizes."""
    out = {}
    try:
        from tetris import game
        for k in sorted(dir(game)):
            if k.startswith(("TETRIO_", "MESSINESS_")) or k == "GARBAGE_CAP":
                out[k] = getattr(game, k)
        out["ALLOW_180"] = game.sim.ALLOW_180
        out["attack_model"] = "ported from TETR.IO C# environment (btb chaining, mini spins, multiplier combo)"
    except Exception as e:
        out["error"] = repr(e)
    try:
        import agents
        out["REWARD_SCALE"] = agents.REWARD_SCALE
    except Exception:
        pass
    return out


def _append_csv(path: Path, cols, row: dict):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


class RunLog:
    METRIC_COLS = ["iter", "loss", "pieces", "attack_per_piece", "lines_per_piece", "avg_height", "timeouts",
                   "matches", "buffer", "seconds"]

    def __init__(self, name: str, config: dict, runs_dir: str = "runs"):
        self.runs_dir = Path(runs_dir)
        self.name = name
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")
        self.run_id = time.strftime("%Y%m%d_%H%M") + "_" + name
        self.dir = self.runs_dir / self.run_id
        n = 2
        while self.dir.exists():
            self.run_id = f"{time.strftime('%Y%m%d_%H%M')}_{name}_{n}"
            self.dir = self.runs_dir / self.run_id
            n += 1
        self.dir.mkdir(parents=True)
        self.config = dict(config)
        self.git = git_info()
        self.last = {}
        self.iters_done = 0
        self._t0 = time.time()
        full = {"run_id": self.run_id, "name": name, "started": self.started, **self.git,
                "versions": versions(), "game_constants": game_constants(), "config": self.config}
        (self.dir / "config.json").write_text(json.dumps(full, indent=2, default=str), encoding="utf-8")

    @property
    def model_path(self) -> str:
        return str(self.dir / "model.pt")

    def log_iter(self, **metrics):
        self.iters_done = metrics.get("iter", self.iters_done + 1)
        self.last = metrics
        _append_csv(self.dir / "metrics.csv", self.METRIC_COLS, metrics)

    def finish(self, status: str = "completed"):
        c = self.config
        row = {"run_id": self.run_id, "name": self.name, "started": self.started, "status": status,
               **self.git, "iters_done": self.iters_done,
               **{k: c.get(k) for k in ("lr", "gamma", "eps", "shaping", "shaping_lam", "seed", "save_every", "matches", "steps", "batch",
                                        "max_pieces", "target_sync")},
               "final_loss": self.last.get("loss"),
               "final_attack_per_piece": self.last.get("attack_per_piece"),
               "final_pieces": self.last.get("pieces"),
               "minutes": round((time.time() - self._t0) / 60, 1)}
        _append_csv(self.runs_dir / "index.csv", INDEX_COLS, row)


def log_eval(run_dir, record: dict):
    """Append one evaluation record to <run_dir>/eval.jsonl."""
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **git_info(),
           "game_constants": game_constants(), **record}
    with open(Path(run_dir) / "eval.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")