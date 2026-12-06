#!/bin/bash
#SBATCH --job-name=r50_prep
#SBATCH --partition=rocky
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

module load Python/Anaconda_v03.2023
source activate jnd_env

set -euo pipefail

REPO_DIR="/home/misavinov/scratch/ws/my_space/foveated-jnd"
DATA_DIR="/scratch/ws/misavinov-my_space/imagenet100"

DETECTORS=("unisal" "inspyrenet")
DETECTOR="${DETECTORS[$SLURM_ARRAY_TASK_ID]}"
OUT_DIR="/scratch/ws/misavinov-my_space/imagenet100_xzk_16in_1to1_${DETECTOR}"

mkdir -p logs "$OUT_DIR"
cd "$REPO_DIR"

echo "=== Preparing ResNet-50 HDF5: detector=${DETECTOR} -> ${OUT_DIR} ==="

python imagenet100-resnet50/preprocess.py \
    --detector "$DETECTOR" \
    --inspyrenet-mode fast \
    --mask-threshold 0.5 \
    --min-component-pixels 50 \
    --data-dir "$DATA_DIR" \
    --out-dir "$OUT_DIR" \
    --splits train validation test \
    --loss-mode square \
    --width-px 1920 \
    --height-px 1080 \
    --diagonal-inch 16.0 \
    --batch-size 64 \
    --num-workers 8
