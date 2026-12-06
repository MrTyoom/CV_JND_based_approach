#!/bin/bash
set -euo pipefail

mkdir -p logs

J1=$(sbatch --parsable hpc_sbatch_files/run_01_prepare.sh)
J2=$(sbatch --parsable --dependency=afterok:${J1} hpc_sbatch_files/run_02_train.sh)
J3=$(sbatch --parsable --dependency=afterok:${J2} hpc_sbatch_files/run_03_evaluate.sh)

echo "Submitted pipeline:"
echo "  1. Prepare  (array 0-1):   job ${J1}"
echo "  2. Train    (array 0-4%4): job ${J2} (afterok:${J1})"
echo "  3. Evaluate (array 0-3):   job ${J3} (afterok:${J2})"
