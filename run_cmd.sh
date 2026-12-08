#!/bin/bash
# Generic Turing job: runs whatever command you pass, inside the conda env "myenv".
# Usage:  sbatch --job-name=NAME --partition=academic --output=runs/NAME/slurm_%j.out \
#               --cpus-per-task=4 run_cmd.sh python -u eval_agents.py ... --workers 4
# (create runs/NAME first; Slurm will not make the folder. Keep --workers <= --cpus-per-task)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16g
#SBATCH --time=0-06:00:00
##SBATCH --gres=gpu:1            # evaluation and pretraining do not need a GPU

cd "$SLURM_SUBMIT_DIR"

# Jobs inherit the shell they were submitted from. If that shell had the Python module loaded,
# its python outranks the conda one. Drop all modules, then put myenv's python first.
module purge 2>/dev/null || true
source ~/miniconda3/etc/profile.d/conda.sh
conda activate myenv || { echo "could not activate conda env myenv"; exit 1; }
export PATH="$CONDA_PREFIX/bin:$PATH"
hash -r

PYPREFIX=$(python -c "import sys; print(sys.prefix)")
[ "$PYPREFIX" = "$CONDA_PREFIX" ] || { echo "wrong python: prefix $PYPREFIX, expected $CONDA_PREFIX"; exit 1; }
python -c "import numpy, torch" || { echo "numpy/torch missing in $CONDA_PREFIX"; exit 1; }

export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export OMP_NUM_THREADS=1        # parallelism comes from --workers, not from BLAS threads

which python
python --version
echo "cmd: $* | job=$SLURM_JOB_ID host=$(hostname) start=$(date)"
"$@"
echo "finished $(date)"
