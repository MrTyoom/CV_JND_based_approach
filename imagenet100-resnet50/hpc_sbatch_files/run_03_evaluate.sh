#!/bin/bash
#SBATCH --job-name=r50_eval
#SBATCH --output=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50/logs/eval_models-%A_task%a.log
#SBATCH --error=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50/logs/eval_models-%A_task%a.err
#SBATCH --array=0-3
#SBATCH --time=06:00:00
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
H5_BASE="/scratch/ws/misavinov-my_space/imagenet100_xzk_16in_1to1"
CKPT_ROOT="/home/misavinov/weights/imagenet100-resnet50"

DETECTORS=("unisal" "unisal" "inspyrenet" "inspyrenet")
MODES=("xzk" "kkk" "xzk" "kkk")

DETECTOR="${DETECTORS[$SLURM_ARRAY_TASK_ID]}"
MODE="${MODES[$SLURM_ARRAY_TASK_ID]}"
TAG="${DETECTOR}_${MODE}"

H5_DIR="${H5_BASE}_${DETECTOR}"
OUT_DIR="${REPO_DIR}/imagenet100-resnet50/results/${TAG}"

mkdir -p "$REPO_DIR/imagenet100-resnet50/logs" "$OUT_DIR"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

echo "Evaluating ResNet-50: ${TAG}"

python imagenet100-resnet50/val.py \
    --detector "$DETECTOR" \
    --inspyrenet-mode fast \
    --mask-threshold 0.5 \
    --min-component-pixels 50 \
    --data-dir "$DATA_DIR" \
    --h5-dir "$H5_DIR" \
    --rgb-ckpt "$CKPT_ROOT/rgb/best.pt" \
    --xzk-ckpt "$CKPT_ROOT/$DETECTOR/$MODE/best.pt" \
    --xzk-mode "$MODE" \
    --out-dir "$OUT_DIR" \
    --batch-size 64 \
    --num-workers 8 \
    --eps 1 2 4 8 \
    --pgd-steps 10
