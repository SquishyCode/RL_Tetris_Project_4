#!/bin/bash
# Submits every run below. Each run gets its own folder: runs/<name>/slurm_<jobid>.out/.err
# Usage:  bash submit_all.sh
set -euo pipefail

PARTITION="academic"   # academic (class use), short, or long
ROOT="runs"

runs=(
  "baseline_s1_long none 1"
  "shapeA_s1_long   A    1"
  "shapeB_s1_long   B    1"
)

for r in "${runs[@]}"; do
  read -r NAME SHAPING SEED <<< "$r"
  mkdir -p "$ROOT/$NAME"           
  sbatch --job-name="$NAME" --partition="$PARTITION" \
         --output="$ROOT/$NAME/slurm_%j.out" \
         --error="$ROOT/$NAME/slurm_%j.err" \
         train_job.sh "$NAME" "$SHAPING" "$SEED"
done
