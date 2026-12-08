#!/usr/bin/env python3
"""
analyze_runs.py - summarize and compare training runs from their log output.

Parses lines like
  iter 1500 | pieces   261 | attack/piece 0.004 | lines/piece 0.011 | height 14.4 | timeouts 0/4 | buf 200000 | loss 0.0128 | 5s
from Slurm logs (slurm_<jobid>.out) or any text log, groups them by run name, and writes
  <out>/summary.csv        one row per run
  <out>/curves.png         smoothed learning curves for every run (needs matplotlib)
and prints comparison tables.

Run name = the log's folder name with a leading YYYYMMDD_HHMM_ stamp removed
(runs/baseline_s1/slurm_123.out -> baseline_s1). Names ending in _s<N> are treated as seed N
of the config without the suffix, so several seeds get averaged automatically.

Usage:
  python analyze_runs.py runs
  python analyze_runs.py runs/baseline_s1/slurm_1.out runs/shapeA_s1/slurm_2.out
  python analyze_runs.py runs --window 100 --smooth 50 --baseline baseline --out analysis
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

LINE = re.compile(
    r"iter\s+(\d+)\s*\|\s*pieces\s+(\d+)\s*\|\s*attack/piece\s+([-+\w.]+)\s*\|\s*"
    r"lines/piece\s+([-+\w.]+)\s*\|\s*height\s+([-+\w.]+)\s*\|\s*timeouts\s+(\d+)/(\d+)\s*\|\s*"
    r"buf\s+(\d+)\s*\|\s*loss\s+([-+\w.]+)\s*\|\s*(\d+)s"
)
CKPT = re.compile(r"^\s*(snapshot|checkpoint):\s*(\S+)")
STAMP = re.compile(r"^\d{8}_\d{4}_")
SEED = re.compile(r"_s\d+$")

METRICS = [  # key, label, higher_is_better
    ("pieces_per_match", "pieces/match", True),
    ("attack", "attack/piece", True),
    ("lines", "lines/piece", True),
    ("height", "height", False),
    ("loss", "loss", False),
]


# ------------------------------------------------------------------ parsing
def parse_log(path: Path):
    rows, ckpt = {}, None
    for text in path.read_text(errors="replace").splitlines():
        m = LINE.search(text)
        if m:
            it, pieces, att, lin, hei, to, matches, buf, loss, secs = m.groups()
            rows[int(it)] = (int(pieces), float(att), float(lin), float(hei), int(to),
                             int(matches), int(buf), float(loss), int(secs))
            continue
        c = CKPT.match(text)
        if c:
            ckpt = c.group(2)
    if not rows:
        return None
    its = sorted(rows)
    a = np.array([rows[i] for i in its], dtype=float)
    return {
        "path": path,
        "iter": np.array(its),
        "pieces_per_match": a[:, 0] / np.maximum(a[:, 5], 1),
        "attack": a[:, 1], "lines": a[:, 2], "height": a[:, 3],
        "timeouts": a[:, 4], "matches": a[:, 5], "loss": a[:, 7], "secs": a[:, 8],
        "checkpoint": ckpt,
    }


def run_name(path: Path) -> str:
    base = path.parent.name if path.parent.name not in ("", ".", "runs") else path.stem
    return STAMP.sub("", base)


def find_logs(args_paths):
    found = []
    for p in map(Path, args_paths):
        if p.is_dir():
            found += [q for q in p.rglob("*") if q.suffix in (".out", ".log", ".txt") and q.is_file()]
        elif p.is_file():
            found.append(p)
        else:
            print(f"warning: {p} not found", file=sys.stderr)
    return found


# ------------------------------------------------------------------ stats helpers
def rolling(x, w):
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty(len(x))
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def slope_per_100(iters, y, n):
    n = min(n, len(y))
    if n < 20:
        return float("nan")
    return float(np.polyfit(iters[-n:], y[-n:], 1)[0] * 100)


def summarize(d, window, trend_n):
    w = min(window, len(d["iter"]))
    out = {"iters": int(d["iter"][-1]), "n_logged": len(d["iter"]),
           "hours": float(d["secs"].sum() / 3600),
           "timeouts": int(d["timeouts"].sum()),
           "zero_attack_iters_pct": float(100 * np.mean(d["attack"][-w:] == 0)),
           "checkpoint": d["checkpoint"] or ""}
    for key, _, _ in METRICS:
        y = d[key]
        sm = rolling(y, w)
        full = sm[w - 1:]  # only windows that are completely filled
        higher_better = key not in ("height", "loss")
        best_i = (w - 1) + int(np.argmax(full) if higher_better else np.argmin(full))
        out[key + "_first"] = float(y[:w].mean())
        out[key + "_last"] = float(y[-w:].mean())
        out[key + "_std"] = float(y[-w:].std())
        out[key + "_best"] = float(sm[best_i])
        out[key + "_best_iter"] = int(d["iter"][best_i])
        out[key + "_trend"] = slope_per_100(d["iter"], y, trend_n)
    return out


# ------------------------------------------------------------------ printing
def table(headers, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = "  ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(r)))


def fmt(m, key, digits):
    return f"{m[key + '_last']:.{digits}f} ± {m[key + '_std']:.{digits}f}"


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("paths", nargs="*", default=["runs"], help="log files or folders (default: runs)")
    ap.add_argument("--window", type=int, default=100, help="iterations in the 'final' window")
    ap.add_argument("--smooth", type=int, default=50, help="rolling-mean window for plots")
    ap.add_argument("--trend", type=int, default=500, help="iterations used for the trend slope")
    ap.add_argument("--baseline", default="", help="run or config name to compare against")
    ap.add_argument("--out", default="analysis", help="output folder")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    # one log per run name: the one that got furthest (newest wins ties)
    best = {}
    for p in find_logs(a.paths):
        d = parse_log(p)
        if d is None:
            continue
        name = run_name(p)
        key = (int(d["iter"][-1]), p.stat().st_mtime)
        if name not in best or key > best[name][0]:
            best[name] = (key, d)
    if not best:
        sys.exit("no training log lines found (expected 'iter N | pieces ... | loss ...')")
    runs = {n: v[1] for n, v in sorted(best.items())}
    stats = {n: summarize(d, a.window, a.trend) for n, d in runs.items()}

    print(f"Parsed {len(runs)} run(s). 'final' = mean ± std over the last {a.window} iterations.\n")
    for n, d in runs.items():
        print(f"  {n:<22} {stats[n]['iters']:>5} iters   {d['path']}")
    print()

    table(["run", "iters", "pieces/match", "attack/piece", "lines/piece", "height", "loss",
           "timeouts", "hours"],
          [[n, s["iters"], fmt(s, "pieces_per_match", 1), fmt(s, "attack", 3), fmt(s, "lines", 3),
            fmt(s, "height", 1), fmt(s, "loss", 4), s["timeouts"], f"{s['hours']:.1f}"]
           for n, s in stats.items()])

    print(f"\nProgress: first {a.window} iters -> last {a.window} iters, best smoothed window, "
          f"trend per 100 iters over the last {a.trend}")
    rows = []
    for n, s in stats.items():
        rows.append([n,
                     f"{s['attack_first']:.3f} -> {s['attack_last']:.3f}",
                     f"{s['lines_first']:.3f} -> {s['lines_last']:.3f}",
                     f"{s['height_first']:.1f} -> {s['height_last']:.1f}",
                     f"{s['attack_best']:.3f} @{s['attack_best_iter']}",
                     f"{s['attack_trend']:+.4f}", f"{s['lines_trend']:+.4f}",
                     f"{s['height_trend']:+.2f}"])
    table(["run", "attack", "lines", "height", "best attack (smoothed)",
           "d attack/100", "d lines/100", "d height/100"], rows)

    # ---- seeds grouped by config
    configs = {}
    for n in stats:
        configs.setdefault(SEED.sub("", n), []).append(n)
    if any(len(v) > 1 for v in configs.values()):
        print("\nAcross seeds (mean ± std of each seed's final-window mean):")
        rows = []
        for cfg, names in configs.items():
            def ms(key, dig):
                v = np.array([stats[x][key + "_last"] for x in names])
                return f"{v.mean():.{dig}f} ± {v.std():.{dig}f}"
            rows.append([cfg, len(names), ms("attack", 3), ms("lines", 3), ms("height", 1),
                         ms("pieces_per_match", 1)])
        table(["config", "seeds", "attack/piece", "lines/piece", "height", "pieces/match"], rows)

    # ---- comparison with a baseline
    if a.baseline:
        base_names = configs.get(a.baseline) or ([a.baseline] if a.baseline in stats else [])
        if not base_names:
            print(f"\nbaseline '{a.baseline}' not found among {list(stats)}")
        else:
            print(f"\nDifference in final-window mean vs baseline '{a.baseline}' "
                  f"(positive = higher; height and loss: lower is better):")
            rows = []
            for cfg, names in configs.items():
                if names == base_names:
                    continue
                row = [cfg]
                for key, _, _ in METRICS:
                    b = np.mean([stats[x][key + "_last"] for x in base_names])
                    c = np.mean([stats[x][key + "_last"] for x in names])
                    row.append(f"{c - b:+.4f}")
                rows.append(row)
            table(["config"] + [m[1] for m in METRICS], rows)
            if max(len(v) for v in configs.values()) < 2:
                print("note: one seed per config, so differences are a single sample, not evidence.")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["run"] + list(next(iter(stats.values())).keys())
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for n, s in stats.items():
            w.writerow([n] + [s[c] for c in cols[1:]])
    print(f"\nwrote {out / 'summary.csv'}")

    if a.no_plot:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots (pip install matplotlib)")
        return
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (key, label, _) in zip(axes.flat, METRICS):
        for n, d in runs.items():
            ax.plot(d["iter"], d[key], alpha=0.15, linewidth=0.7)
            ax.plot(d["iter"], rolling(d[key], a.smooth), linewidth=1.8, label=n,
                    color=ax.lines[-1].get_color())
        ax.set_title(label)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
    ax = axes.flat[5]
    names = list(stats)
    vals = [stats[n]["attack_last"] for n in names]
    errs = [stats[n]["attack_std"] for n in names]
    ax.bar(names, vals, yerr=errs, capsize=4)
    ax.set_title(f"attack/piece, last {a.window} iters (± std)")
    ax.tick_params(axis="x", rotation=30)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"Training runs (thin = raw, thick = {a.smooth}-iteration rolling mean)")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=130)
    print(f"wrote {out / 'curves.png'}")


if __name__ == "__main__":
    main()
