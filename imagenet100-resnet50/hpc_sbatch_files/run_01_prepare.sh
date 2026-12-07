#!/bin/bash
#SBATCH --job-name=r50_prep
#SBATCH --output=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50/logs/prep_data-%A_task%a.log
#SBATCH --error=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50/logs/prep_data-%A_task%a.err
#SBATCH --array=0-1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --partition=rocky

module purge
module load Python
source activate jnd_env

set -euo pipefail

REPO_DIR="/home/misavinov/scratch/ws/my_space/foveated-jnd"
DATA_DIR="/scratch/ws/misavinov-my_space/imagenet100"

DETECTORS=("unisal" "inspyrenet")
DETECTOR="${DETECTORS[$SLURM_ARRAY_TASK_ID]}"
OUT_DIR="/scratch/ws/misavinov-my_space/imagenet100_xzk_16in_1to1_${DETECTOR}"

mkdir -p "$REPO_DIR/imagenet100-resnet50/logs" "$OUT_DIR"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

echo "Preparing ResNet-50 HDF5: detector=${DETECTOR} -> ${OUT_DIR}"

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
