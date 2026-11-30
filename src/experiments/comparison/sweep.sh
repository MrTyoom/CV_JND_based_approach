#!/bin/bash
#SBATCH --job-name=cornet-sweep
#SBATCH --partition=rocky
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/sweep_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CORNET_VENV:-$HOME/venvs/cornet}/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
exec python3 -u sweep_conditional.py "$@"
