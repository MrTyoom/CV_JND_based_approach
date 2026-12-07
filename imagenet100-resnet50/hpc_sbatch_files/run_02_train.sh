#!/bin/bash
#SBATCH --job-name=r50_train
#SBATCH --output=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50/logs/train_models-%A_task%a.log
#SBATCH --error=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50/logs/train_models-%A_task%a.err
#SBATCH --array=0-4%4
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=6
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

MODES=("rgb" "xzk" "kkk" "xzk" "kkk")
DETECTORS=("none" "unisal" "unisal" "inspyrenet" "inspyrenet")

MODE="${MODES[$SLURM_ARRAY_TASK_ID]}"
DETECTOR="${DETECTORS[$SLURM_ARRAY_TASK_ID]}"

if [ "$DETECTOR" = "none" ]; then
    H5_DIR="${H5_BASE}_unisal"
    OUT_DIR="${CKPT_ROOT}"
    RES_DIR="${REPO_DIR}/imagenet100-resnet50/results/rgb"
else
    H5_DIR="${H5_BASE}_${DETECTOR}"
    OUT_DIR="${CKPT_ROOT}/${DETECTOR}"
    RES_DIR="${REPO_DIR}/imagenet100-resnet50/results/${DETECTOR}_${MODE}"
fi

mkdir -p "$REPO_DIR/imagenet100-resnet50/logs" "$OUT_DIR" "$RES_DIR"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

echo "Training ResNet-50: detector=${DETECTOR}, mode=${MODE} -> weights:${OUT_DIR}/${MODE}, results:${RES_DIR}"

python imagenet100-resnet50/train.py \
    --mode "$MODE" \
    --data-dir "$DATA_DIR" \
    --h5-dir "$H5_DIR" \
    --out-dir "$OUT_DIR" \
    --results-dir "$RES_DIR" \
    --epochs 100 \
    --warmup-epochs 5 \
    --batch-size 128 \
    --lr 1e-3 \
    --weight-decay 1e-2 \
    --label-smoothing 0.1 \
    --cutmix-prob 0.5 \
    --cutmix-alpha 1.0 \
    --num-workers 6
