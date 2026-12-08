#!/bin/bash
# Overnight batch. Run from the project folder (next to train.py) with myenv active:
#     conda activate myenv && bash overnight.sh
# 1. smoke-tests pretrain.py and search on the login node (~3 min); failures only skip the jobs
#    that depend on them
# 2. submits independent jobs: shapeA/shapeB seed 2 from scratch (4000 iters), search eval of your
#    existing 3500-iteration snapshots
# 3. if pretraining works: pretrain -> {evaluate it, fine-tune it}; then a final evaluation of
#    everything once the long runs finish (afterany, so it still runs if one hits the time limit)
set -u
RUNCMD=slurm/run_cmd.sh; [ -f "$RUNCMD" ] || RUNCMD=run_cmd.sh
[ -f "$RUNCMD" ] || { echo "run_cmd.sh not found"; exit 1; }
PART=${PART:-academic}
A1=runs/20261205_1716_shapeA_s1_long/model_it03500.pt
B1=runs/20261206_0416_shapeB_s1_long/model_it03500.pt
mkdir -p runs/pretrain runs/eval runs/shapeA_s2_long runs/shapeB_s2_long runs/ftA_s1

ok_pre=1; ok_search=1
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  python -c "import numpy, torch" 2>/dev/null || { echo "activate myenv first (numpy/torch not found)"; exit 1; }
  echo "smoke test: pretrain.py ..."
  python pretrain.py --games 2 --workers 1 --epochs 1 --max-pieces 20 --out /tmp/pre_smoke.pt \
      > /tmp/smoke_pre.log 2>&1 && echo "  ok" || { ok_pre=0; echo "  FAILED (skipping the pretrain chain):"; tail -6 /tmp/smoke_pre.log; }
  echo "smoke test: search ..."
  python eval_agents.py search:heuristic --games 1 --max-pieces 15 --depth 2 --beam 3 \
      > /tmp/smoke_search.log 2>&1 && echo "  ok" || { ok_search=0; echo "  FAILED (skipping search evals):"; tail -6 /tmp/smoke_search.log; }
fi

sub() { sbatch --parsable --partition="$PART" "$@"; }
TRAIN_ARGS="--matches 4 --steps 200 --save-every 250"

# ---- independent: from-scratch seed-2 runs (same recipe as the long runs, 4000 iterations)
J5=$(sub --job-name=A_s2 --cpus-per-task=4 --time=0-10:00:00 --output=runs/shapeA_s2_long/slurm_%j.out \
     $RUNCMD env OMP_NUM_THREADS=4 python -u train.py --name shapeA_s2_long --shaping A --iters 4000 --seed 2 $TRAIN_ARGS)
J6=$(sub --job-name=B_s2 --cpus-per-task=4 --time=0-10:00:00 --output=runs/shapeB_s2_long/slurm_%j.out \
     $RUNCMD env OMP_NUM_THREADS=4 python -u train.py --name shapeB_s2_long --shaping B --iters 4000 --seed 2 $TRAIN_ARGS)
echo "scratch runs: A_s2=$J5 B_s2=$J6"
DEPS="$J5:$J6"; EXTRA_AGENTS=""

# ---- independent: does search help your existing RL networks?
if [ $ok_search = 1 ]; then
  J7=$(sub --job-name=search_eval --cpus-per-task=4 --time=0-03:00:00 --output=runs/eval/search_existing_%j.out \
       $RUNCMD python -u eval_agents.py greedy search:heuristic A3500=$A1 SA3500=search:$A1 B3500=$B1 SB3500=search:$B1 \
       --games 10 --depth 3 --beam 6 --workers 4 --csv runs/eval/search_existing.csv)
  echo "search eval of existing snapshots: $J7"
fi

# ---- chain: pretrain -> evaluate / fine-tune
if [ $ok_pre = 1 ]; then
  J1=$(sub --job-name=pretrain --cpus-per-task=8 --mem=32g --time=0-05:00:00 --output=runs/pretrain/slurm_%j.out \
       $RUNCMD python -u pretrain.py --games 150 --workers 8 --shaping A \
       --save-data runs/pretrain/data.npz --out runs/pretrain/pretrained.pt)
  PRE_AGENTS="greedy pre=runs/pretrain/pretrained.pt"
  [ $ok_search = 1 ] && PRE_AGENTS="$PRE_AGENTS SPRE=search:runs/pretrain/pretrained.pt search:heuristic"
  J2=$(sub --dependency=afterok:$J1 --kill-on-invalid-dep=yes --job-name=pre_eval --cpus-per-task=4 --time=0-03:00:00 \
       --output=runs/eval/pretrain_%j.out $RUNCMD python -u eval_agents.py $PRE_AGENTS \
       --games 20 --depth 3 --beam 6 --workers 4 --csv runs/eval/pretrain.csv)
  J3=$(sub --dependency=afterok:$J1 --kill-on-invalid-dep=yes --job-name=ftA --cpus-per-task=4 --time=0-10:00:00 \
       --output=runs/ftA_s1/slurm_%j.out $RUNCMD env OMP_NUM_THREADS=4 python -u train.py --name ftA_s1 \
       --init runs/pretrain/pretrained.pt --lr 1e-4 --shaping A --iters 4000 --seed 1 $TRAIN_ARGS)
  echo "pretrain=$J1 -> eval=$J2, finetune=$J3"
  DEPS="$DEPS:$J3"; EXTRA_AGENTS='ftA=$(ls -d runs/*_ftA_s1/model.pt | tail -1)'
  [ $ok_search = 1 ] && EXTRA_AGENTS="$EXTRA_AGENTS"' SftA=search:$(ls -d runs/*_ftA_s1/model.pt | tail -1)'
fi

# ---- final comparison once the long runs end (afterany: still runs if one hits its time limit)
FINAL='python -u eval_agents.py greedy A2=$(ls -d runs/*_shapeA_s2_long/model.pt | tail -1) B2=$(ls -d runs/*_shapeB_s2_long/model.pt | tail -1)'
FINAL="$FINAL $EXTRA_AGENTS --games 20 --depth 3 --beam 6 --workers 4 --csv runs/eval/final.csv"
J4=$(sub --dependency=afterany:$DEPS --job-name=final_eval --cpus-per-task=4 --time=0-04:00:00 \
     --output=runs/eval/final_%j.out $RUNCMD bash -c "$FINAL")
echo "final evaluation (after $DEPS): $J4"
echo; echo "submitted. check with: squeue -u \$USER"
