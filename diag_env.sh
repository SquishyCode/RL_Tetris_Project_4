#!/bin/bash
# Prints which Python a Slurm job really uses and whether it can import numpy/torch.
# Usage: sbatch --partition=academic --output=diag_%j.out diag_env.sh   then: cat diag_<jobid>.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2g
#SBATCH --time=0-00:05:00

cd "$SLURM_SUBMIT_DIR"
echo "== before activating =="
which -a python python3
echo "PYTHONPATH=$PYTHONPATH  PYTHONHOME=$PYTHONHOME  VIRTUAL_ENV=$VIRTUAL_ENV"
echo "loaded modules:"; module list 2>&1 | head -5

source ~/miniconda3/etc/profile.d/conda.sh
conda activate myenv
echo; echo "== after: conda activate myenv =="
echo "CONDA_PREFIX=$CONDA_PREFIX"
which -a python
python --version
python -c "import sys; print('executable:', sys.executable)"
python -c "import numpy; print('numpy', numpy.__version__, 'from', numpy.__file__)" 2>&1 | tail -1
python -c "import torch; print('torch', torch.__version__)" 2>&1 | tail -1
echo; echo "== conda envs =="; conda env list
