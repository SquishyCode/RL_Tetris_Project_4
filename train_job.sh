#!/bin/bash
# One training run. Do not sbatch this directly; use submit_all.sh, which sets the job name
# and the per-run log folder. Usage (via sbatch):  train_job.sh NAME SHAPING SEED
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8g
#SBATCH --time=0-12:00:00
#SBATCH --gres=gpu:1            # uncomment (remove one #) if train.py uses CUDA
##SBATCH --account=YOUR_ACCOUNT  # only if Slurm says "Invalid account or account/partition"

NAME="$1"; SHAPING="$2"; SEED="$3"

cd "$SLURM_SUBMIT_DIR"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate myenv
module load cuda               # only if using a GPU and you uncomment --gres=gpu:1

export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy   # pygame must run headless on a node
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

which python
python --version

echo "run=$NAME shaping=$SHAPING seed=$SEED job=$SLURM_JOB_ID host=$(hostname) start=$(date)"

python -u train.py --name "$NAME" --shaping "$SHAPING" \
    --iters 10000 --matches 4 --steps 200 --seed "$SEED" --save-every 250

echo "finished $(date)"