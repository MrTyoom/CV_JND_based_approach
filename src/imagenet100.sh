#!/bin/bash
#SBATCH --partition=rocky
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/imagenet100_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/venvs/cornet/bin/activate"
export PYTHONUNBUFFERED=1
seed=${SEED:-42}
root=results/imagenet100
common=(--seed "$seed" --dataset bestornot04/imagenet-100 --output-dir "$root")
case "$1" in
  baseline) python main.py "${common[@]}" --name baseline --weights "${CORNET_WEIGHTS:-$HOME/conditional-noise/weights.pth}" --head-epochs 10 --full-epochs 40 ;;
  conditional) python main_conditional.py "${common[@]}" --name conditional --baseline-dir "$root/baseline/seed_$seed" --epochs 100 --max-sigma 3 --save-final-checkpoint ;;
  evaluate)
    levels=(0 0.1 0.25 0.4 0.5 0.7 0.85 1 1.25 1.5 1.75 2 2.25 2.5 2.75 3)
    i=${SLURM_ARRAY_TASK_ID:-0}
    if ((i == 16)); then profile=(1 .5 0 .25); else level=${levels[$i]}; profile=("$level" "$level" "$level" "$level"); fi
    for eps in 1 2 4 8; do
      for attack in fgsm pgd; do
        python imagenet100_eval.py --seed "$seed" --profile "${profile[@]}" --epsilon "$eps" --attack "$attack"
      done
    done ;;
  *) exit 2 ;;
esac
