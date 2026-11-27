"""
compare_runs.py - first-N vs last-N averages of the training metrics for every run in runs/.

Single iterations are noisy (a handful of games each), so compare window averages instead.
Columns that a run did not log (older runs have no lines_per_piece or avg_height) show '-'.

Usage:  python compare_runs.py [--runs-dir runs] [--window 50]
"""
import argparse
import csv
from pathlib import Path

METRICS = ["attack_per_piece", "lines_per_piece", "avg_height", "pieces", "timeouts"]


def window_mean(rows, col, first, n):
    vals = []
    for r in (rows[:n] if first else rows[-n:]):
        try:
            vals.append(float(r[col]))
        except (KeyError, TypeError, ValueError):
            pass
    return sum(vals) / len(vals) if vals else None


def fmt(x):
    return "-" if x is None else f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--window", type=int, default=50)
    a = ap.parse_args()
    runs = sorted(p for p in Path(a.runs_dir).glob("*") if (p / "metrics.csv").exists())
    if not runs:
        raise SystemExit(f"no runs with metrics.csv under {a.runs_dir}/")
    for m in METRICS:
        print(f"\n{m}   (first {a.window} -> last {a.window} iterations)")
        for p in runs:
            with open(p / "metrics.csv", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            n = min(a.window, max(len(rows) // 2, 1))
            note = "" if n == a.window else f"  [window shrunk to {n}]"
            print(f"  {p.name:<34} {len(rows):>4} iters   {fmt(window_mean(rows, m, True, n)):>8} -> "
                  f"{fmt(window_mean(rows, m, False, n)):>8}{note}")


if __name__ == "__main__":
    main()